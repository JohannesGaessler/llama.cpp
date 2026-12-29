#pragma once

#include "common-math.cuh"

#include "mmq-config.cuh"
#include "mma.cuh"

using namespace ggml_cuda_mma;

template <ggml_type type, int J, bool fallback>
static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_f(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    GGML_UNUSED(k00);
    using pack_t = std::conditional_t<type == GGML_TYPE_F32, float,
                   std::conditional_t<type == GGML_TYPE_F16, half2, nv_bfloat162>>;
    constexpr int tile_ne_k    = ggml_cuda_mmq_get_tile_ne_k(type, J, fallback, GGML_PREC_UNDEFINED);
    constexpr int sram_padding = ggml_cuda_mmq_get_sram_padding(type, J, fallback, GGML_PREC_UNDEFINED);
    constexpr int sram_stride  = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_UNDEFINED);

    const pack_t * xf = (const pack_t *) x;
    const pack_t * yf = (const pack_t *) y;

    if constexpr (ggml_cuda_mmq_get_config(type, J, fallback, GGML_PREC_UNDEFINED).use_mma()) {
#if defined(AMD_MFMA_AVAILABLE)
        static_assert(sram_padding == 0 || sram_stride % 2 == 0, "MFMA float MMQ requires 8-byte aligned padded rows");
#else
        static_assert(sram_padding == 0 || sram_stride % 4 == 0, "MMA float MMQ requires 16-byte aligned padded rows");
#endif // defined(AMD_MFMA_AVAILABLE)
#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        constexpr data_layout input_layout = get_input_data_layout();
        typedef tile<16,  8, pack_t, input_layout>        tile_A;
        typedef tile<16,  8, pack_t, input_layout>        tile_B;
        typedef tile<16, 16, float,  DATA_LAYOUT_J_MAJOR> tile_C;
#elif defined(VOLTA_MMA_AVAILABLE)
        typedef tile<16,  4, pack_t, DATA_LAYOUT_I_MAJOR>          tile_A;
        typedef tile<16,  4, pack_t, DATA_LAYOUT_I_MAJOR_MIRRORED> tile_B;
        typedef tile<16, 16, float,  DATA_LAYOUT_I_MAJOR>          tile_C;
#else
        typedef tile<16, 8, pack_t> tile_A;
        typedef tile< 8, 8, pack_t> tile_B;
        typedef tile<16, 8, float>  tile_C;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

        constexpr int warp_size     = ggml_cuda_get_physical_warp_size();
        constexpr int nwarps        = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_UNDEFINED) / warp_size;
        constexpr int I             = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_UNDEFINED);
        constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_UNDEFINED);
        constexpr int ntx           = rows_per_warp / tile_C::I; // Number of x minitiles per warp.
        constexpr int nwarps_i      = I / rows_per_warp;
        constexpr int nwarps_j      = nwarps / nwarps_i;
        static_assert(I % rows_per_warp == 0 && nwarps % nwarps_i == 0 && nwarps_j >= 1, "bad warp grid");

        const int i0     = (threadIdx.y / nwarps_j) * rows_per_warp;
        const int j_warp = (threadIdx.y % nwarps_j) * tile_C::J;

        static_assert(tile_A::J == tile_B::J, "tile_A and tile_B must have the same K width");
        static_assert(tile_ne_k % tile_A::J == 0, "tile_ne_k must be a multiple of tile_A::J");
        static_assert(sizeof(tile_C) == tile_C::ne * sizeof(float), "tile_C must have no padding");
        tile_C * C = (tile_C *) sum;

#if !defined(AMD_MFMA_AVAILABLE) && !defined(AMD_WMMA_AVAILABLE) && !defined(VOLTA_MMA_AVAILABLE) && defined(TURING_MMA_AVAILABLE)
        if constexpr (J >= 2 * nwarps_j * tile_C::J && J % (2 * nwarps_j * tile_C::J) == 0) {
            constexpr int j_step = 2 * nwarps_j * tile_C::J;
            const int a_lane_i  = threadIdx.x % 16;
            const int a_lane_j  = (threadIdx.x / 16) * 4;
            const int b_lane_i  = threadIdx.x % 8;
            const int b_lane_c  = ((threadIdx.x / 8) % 2) * 4;
            const int b_lane_r0 = (threadIdx.x < 16 ? j_warp : (nwarps_j*tile_C::J + j_warp)) + b_lane_i;
#if CUDART_VERSION >= 11000
            const uint32_t xf_s = __cvta_generic_to_shared(xf);
            const uint32_t yf_s = __cvta_generic_to_shared(yf);
            const uint32_t a_base = xf_s + uint32_t((i0 + a_lane_i) * sram_stride + a_lane_j) * sizeof(pack_t);
            const uint32_t b_base = yf_s + uint32_t(b_lane_r0 * sram_stride + b_lane_c) * sizeof(pack_t);
#endif // CUDART_VERSION >= 11000
            auto load_A_one = [&](tile_A & A_dst, const int n, const int k0_a) {
#if CUDART_VERSION >= 11000
                uint32_t addr;
                if constexpr (sram_padding == 0) {
                    const int offset_ij = swizzle<sram_stride, pack_t>((i0 + n*tile_A::I + a_lane_i) * sram_stride + k0_a + a_lane_j, a_lane_i);
                    addr = xf_s + uint32_t(offset_ij) * sizeof(pack_t);
                } else {
                    addr = a_base + uint32_t(n*tile_A::I * sram_stride + k0_a) * sizeof(pack_t);
                }
                int * Ai = (int *) A_dst.x;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                    : "=r"(Ai[0]), "=r"(Ai[1]), "=r"(Ai[2]), "=r"(Ai[3])
                    : "r"(addr));
#else
                if constexpr (sram_padding == 0) {
                    load_ldmatrix_swizzled<sram_stride>(A_dst, xf, (i0 + n*tile_A::I)*sram_stride + k0_a);
                } else {
                    load_ldmatrix(A_dst, xf + (i0 + n*tile_A::I)*sram_stride + k0_a, sram_stride);
                }
#endif // CUDART_VERSION >= 11000
            };
            auto load_A = [&](tile_A * A_dst, const int k0_a) {
#pragma unroll
                for (int n = 0; n < ntx; ++n) {
                    load_A_one(A_dst[n], n, k0_a);
                }
            };
            auto load_B_pair = [&](tile_B & B0, tile_B & B1, const int j0_b, const int k0_b) {
                int * B0i = (int *) B0.x;
                int * B1i = (int *) B1.x;
#if CUDART_VERSION >= 11000
                uint32_t addr;
                if constexpr (sram_padding == 0) {
                    const int offset_ij = swizzle<sram_stride, pack_t>((j0_b + b_lane_r0) * sram_stride + k0_b + b_lane_c, b_lane_i);
                    addr = yf_s + uint32_t(offset_ij) * sizeof(pack_t);
                } else {
                    addr = b_base + uint32_t(j0_b * sram_stride + k0_b) * sizeof(pack_t);
                }
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                    : "=r"(B0i[0]), "=r"(B0i[1]), "=r"(B1i[0]), "=r"(B1i[1])
                    : "r"(addr));
#else
                int offset_ij = (j0_b + b_lane_r0) * sram_stride + k0_b + b_lane_c;
                if constexpr (sram_padding == 0) {
                    offset_ij = swizzle<sram_stride, pack_t>(offset_ij, b_lane_i);
                }
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                    : "=r"(B0i[0]), "=r"(B0i[1]), "=r"(B1i[0]), "=r"(B1i[1])
                    : "l"(yf + offset_ij));
#endif // CUDART_VERSION >= 11000
            };

            tile_A A_buf[2][ntx];
            tile_B B_pair[2][2];
            load_A(A_buf[0], 0);
            load_B_pair(B_pair[0][0], B_pair[0][1], 0, 0);
            int b_cur = 0;
            constexpr int n_j = J / j_step;

#pragma unroll
            for (int k0 = 0; k0 < tile_ne_k; k0 += tile_A::J) {
                const int k_cur = (k0 / tile_A::J) & 1;
                const int k_nxt = k_cur ^ 1;
#pragma unroll
                for (int j0 = 0; j0 < J; j0 += j_step) {
                    const int ji    = j0 / j_step;
                    const int b_nxt = b_cur ^ 1;
                    if constexpr (n_j >= ntx && ntx > 1) {
                        if (k0 + tile_A::J < tile_ne_k && ji >= n_j - ntx) {
                            load_A_one(A_buf[k_nxt][ji - (n_j - ntx)], ji - (n_j - ntx), k0 + tile_A::J);
                        }
                        if (j0 + j_step < J) {
                            load_B_pair(B_pair[b_nxt][0], B_pair[b_nxt][1], j0 + j_step, k0);
                        } else if (k0 + tile_A::J < tile_ne_k) {
                            load_B_pair(B_pair[b_nxt][0], B_pair[b_nxt][1], 0, k0 + tile_A::J);
                        }
                    } else {
                        if (j0 + j_step < J) {
                            load_B_pair(B_pair[b_nxt][0], B_pair[b_nxt][1], j0 + j_step, k0);
                        } else if (k0 + tile_A::J < tile_ne_k) {
                            load_A(A_buf[k_nxt], k0 + tile_A::J);
                            load_B_pair(B_pair[b_nxt][0], B_pair[b_nxt][1], 0, k0 + tile_A::J);
                        }
                    }
                    const int c_j = j0 / (nwarps_j * tile_C::J);
                    if constexpr (n_j >= 2) {
#pragma unroll
                        for (int n = 0; n < ntx; ++n) {
                            mma(C[c_j*ntx + n],       A_buf[k_cur][n], B_pair[b_cur][0]);
                            mma(C[(c_j + 1)*ntx + n], A_buf[k_cur][n], B_pair[b_cur][1]);
                        }
                    } else {
#pragma unroll
                        for (int n = 0; n < ntx; ++n) {
                            mma(C[c_j*ntx + n], A_buf[k_cur][n], B_pair[b_cur][0]);
                        }
#pragma unroll
                        for (int n = 0; n < ntx; ++n) {
                            mma(C[(c_j + 1)*ntx + n], A_buf[k_cur][n], B_pair[b_cur][1]);
                        }
                    }
                    b_cur = b_nxt;
                }
            }
        } else
#endif // !defined(AMD_MFMA_AVAILABLE) && !defined(AMD_WMMA_AVAILABLE) && !defined(VOLTA_MMA_AVAILABLE) && defined(TURING_MMA_AVAILABLE)
        {
            constexpr int j_step = nwarps_j * tile_C::J;
#if !defined(AMD_MFMA_AVAILABLE) && !defined(AMD_WMMA_AVAILABLE) && !defined(VOLTA_MMA_AVAILABLE) && defined(TURING_MMA_AVAILABLE) && CUDART_VERSION >= 11000
            const uint32_t xf_s = __cvta_generic_to_shared(xf);
            const uint32_t yf_s = __cvta_generic_to_shared(yf);
            const int a_lane_i  = threadIdx.x % 16;
            const int a_lane_j  = (threadIdx.x / 16) * 4;
            const int b_lane_i  = threadIdx.x % 8;
            const int b_lane_c  = ((threadIdx.x / 8) * 4) % 8;
            const uint32_t a_base = xf_s + uint32_t((i0 + a_lane_i) * sram_stride + a_lane_j) * sizeof(pack_t);
            const uint32_t b_base = yf_s + uint32_t((j_warp + b_lane_i) * sram_stride + b_lane_c) * sizeof(pack_t);
#elif defined(VOLTA_MMA_AVAILABLE)
            const int a_row0 = i0 + tile_A::get_i(0);
            const int b_row0 = j_warp + tile_B::get_i(0);
            const uint32_t a_swiz = ((a_row0 & 3) | ((a_row0 & 8) >> 1)) << 2;
            const uint32_t b_swiz = ((b_row0 & 3) | ((b_row0 & 8) >> 1)) << 2;
            const pack_t * xf_row0 = xf + a_row0 * sram_stride;
            const pack_t * yf_row0 = yf + b_row0 * sram_stride;
#endif
            auto load_A_one = [&](tile_A & A_dst, const int n, const int k0_a) {
#if !defined(AMD_MFMA_AVAILABLE) && !defined(AMD_WMMA_AVAILABLE) && !defined(VOLTA_MMA_AVAILABLE) && defined(TURING_MMA_AVAILABLE) && CUDART_VERSION >= 11000
                uint32_t addr;
                if constexpr (sram_padding == 0) {
                    const int offset_ij = swizzle<sram_stride, pack_t>((i0 + n*tile_A::I + a_lane_i) * sram_stride + k0_a + a_lane_j, a_lane_i);
                    addr = xf_s + uint32_t(offset_ij) * sizeof(pack_t);
                } else {
                    addr = a_base + uint32_t(n*tile_A::I * sram_stride + k0_a) * sizeof(pack_t);
                }
                int * Ai = (int *) A_dst.x;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                    : "=r"(Ai[0]), "=r"(Ai[1]), "=r"(Ai[2]), "=r"(Ai[3])
                    : "r"(addr));
#else
                if constexpr (sram_padding == 0) {
#if defined(VOLTA_MMA_AVAILABLE)
                    if constexpr (sram_stride * sizeof(pack_t) % 128 == 0) {
                        ggml_cuda_memcpy_1<4*sizeof(pack_t)>(A_dst.x, xf_row0 + n*tile_A::I*sram_stride + (uint32_t(k0_a) ^ a_swiz));
                    } else {
                        const int row = a_row0 + n*tile_A::I;
                        const uint32_t offset = row * sram_stride + k0_a;
                        ggml_cuda_memcpy_1<4*sizeof(pack_t)>(A_dst.x, xf + ggml_cuda_mmq_swizzle<sram_stride, pack_t>(offset, row));
                    }
#else
                    load_ldmatrix_swizzled<sram_stride>(A_dst, xf, (i0 + n*tile_A::I)*sram_stride + k0_a);
#endif // defined(VOLTA_MMA_AVAILABLE)
                } else {
                    load_ldmatrix(A_dst, xf + (i0 + n*tile_A::I)*sram_stride + k0_a, sram_stride);
                }
#endif
            };
            auto load_A = [&](tile_A * A_dst, const int k0_a) {
#pragma unroll
                for (int n = 0; n < ntx; ++n) {
                    load_A_one(A_dst[n], n, k0_a);
                }
            };
            auto load_B = [&](tile_B & B_dst, const int j0_b, const int k0_b) {
#if !defined(AMD_MFMA_AVAILABLE) && !defined(AMD_WMMA_AVAILABLE) && !defined(VOLTA_MMA_AVAILABLE) && defined(TURING_MMA_AVAILABLE) && CUDART_VERSION >= 11000
                uint32_t addr;
                if constexpr (sram_padding == 0) {
                    const int offset_ij = swizzle<sram_stride, pack_t>((j0_b + j_warp + b_lane_i) * sram_stride + k0_b + b_lane_c, b_lane_i);
                    addr = yf_s + uint32_t(offset_ij) * sizeof(pack_t);
                } else {
                    addr = b_base + uint32_t(j0_b * sram_stride + k0_b) * sizeof(pack_t);
                }
                int * Bi = (int *) B_dst.x;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                    : "=r"(Bi[0]), "=r"(Bi[1])
                    : "r"(addr));
#else
                if constexpr (sram_padding == 0) {
#if defined(VOLTA_MMA_AVAILABLE)
                    if constexpr (sram_stride * sizeof(pack_t) % 128 == 0) {
                        ggml_cuda_memcpy_1<4*sizeof(pack_t)>(B_dst.x, yf_row0 + j0_b*sram_stride + (uint32_t(k0_b) ^ b_swiz));
                    } else {
                        const int row = b_row0 + j0_b;
                        const uint32_t offset = row * sram_stride + k0_b;
                        ggml_cuda_memcpy_1<4*sizeof(pack_t)>(B_dst.x, yf + ggml_cuda_mmq_swizzle<sram_stride, pack_t>(offset, row));
                    }
#else
                    load_ldmatrix_swizzled<sram_stride>(B_dst, yf, (j0_b + j_warp)*sram_stride + k0_b);
#endif // defined(VOLTA_MMA_AVAILABLE)
                } else {
                    load_ldmatrix(B_dst, yf + (j0_b + j_warp)*sram_stride + k0_b, sram_stride);
                }
#endif
            };

            tile_A A_buf[2][ntx];
            tile_B B_buf[2];
            load_A(A_buf[0], 0);
            load_B(B_buf[0], 0, 0);
            int b_cur = 0;
            constexpr int n_j = J / j_step;

#pragma unroll
            for (int k0 = 0; k0 < tile_ne_k; k0 += tile_A::J) {
                const int k_cur = (k0 / tile_A::J) & 1;
                const int k_nxt = k_cur ^ 1;
#pragma unroll
                for (int j0 = 0; j0 < J; j0 += j_step) {
                    const int ji    = j0 / j_step;
                    const int b_nxt = b_cur ^ 1;
                    if constexpr (n_j >= ntx && ntx > 1) {
                        if (k0 + tile_A::J < tile_ne_k && ji >= n_j - ntx) {
                            load_A_one(A_buf[k_nxt][ji - (n_j - ntx)], ji - (n_j - ntx), k0 + tile_A::J);
                        }
                        if (j0 + j_step < J) {
                            load_B(B_buf[b_nxt], j0 + j_step, k0);
                        } else if (k0 + tile_A::J < tile_ne_k) {
                            load_B(B_buf[b_nxt], 0, k0 + tile_A::J);
                        }
                    } else {
                        if (j0 + j_step < J) {
                            load_B(B_buf[b_nxt], j0 + j_step, k0);
                        } else if (k0 + tile_A::J < tile_ne_k) {
                            load_A(A_buf[k_nxt], k0 + tile_A::J);
                            load_B(B_buf[b_nxt], 0, k0 + tile_A::J);
                        }
                    }
                    const int c_j = j0 / j_step;
#if defined(AMD_MFMA_AVAILABLE) && defined(CDNA1)
                    if constexpr (ntx > 1 && (type == GGML_TYPE_F32 || type == GGML_TYPE_BF16)) {
                        using floatx4_t = __attribute__((ext_vector_type(4))) float;
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
#pragma unroll
                            for (int n = 0; n < ntx; ++n) {
                                floatx4_t & acc = reinterpret_cast<floatx4_t &>(C[c_j*ntx + n].x[0]);
                                if constexpr (type == GGML_TYPE_F32) {
                                    acc = __builtin_amdgcn_mfma_f32_16x16x4f32(A_buf[k_cur][n].x[sub], B_buf[b_cur].x[sub], acc, 0, 0, 0);
                                } else {
                                    using bf16x2_t = __attribute__((ext_vector_type(2))) short;
                                    const bf16x2_t & af = reinterpret_cast<const bf16x2_t &>(A_buf[k_cur][n].x[sub]);
                                    const bf16x2_t & bf = reinterpret_cast<const bf16x2_t &>(B_buf[b_cur].x[sub]);
                                    acc = __builtin_amdgcn_mfma_f32_16x16x8bf16(af, bf, acc, 0, 0, 0);
                                }
                            }
                        }
                    } else
#endif // defined(AMD_MFMA_AVAILABLE) && defined(CDNA1)
                    {
#pragma unroll
                        for (int n = 0; n < ntx; ++n) {
                            mma(C[c_j*ntx + n], A_buf[k_cur][n], B_buf[b_cur]);
                        }
                    }
                    b_cur = b_nxt;
                }
            }
        }
    } else {
        constexpr int warp_size = ggml_cuda_get_physical_warp_size();
        constexpr int nthreads  = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_UNDEFINED);
        constexpr int occ       = ggml_cuda_mmq_get_occupancy(type, J, fallback, GGML_PREC_UNDEFINED);
        constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_UNDEFINED);
        constexpr int tn_i      = ggml_cuda_mmq_scalar_tn_i(I, J, nthreads, warp_size);
        constexpr int tn_j      = nthreads / tn_i;
#if defined(V_DOT2_F32_F16_AVAILABLE) || defined(FAST_FP16_AVAILABLE)
        constexpr bool preconvert_f2 = type == GGML_TYPE_BF16;
#else
        constexpr bool preconvert_f2 = type == GGML_TYPE_BF16 || type == GGML_TYPE_F16;
#endif // defined(V_DOT2_F32_F16_AVAILABLE) || defined(FAST_FP16_AVAILABLE)
        constexpr int cpy_bytes = sram_padding % 4 == 0
            ? ((preconvert_f2 && (I / tn_i) * (J / tn_j) >= 64 && occ >= 2) ? 8 : 16)
            : (sram_padding % 2 == 0 ? 8 : 4);
        constexpr int cpy_ne    = cpy_bytes / sizeof(pack_t);
        const int tid = threadIdx.y * warp_size + threadIdx.x;
        const int ti  = tid % tn_i;
        const int tj  = tid / tn_i;

        auto to_float2 = [](const pack_t v) -> float2 {
            if constexpr (type == GGML_TYPE_F16) {
                return __half22float2(v);
            } else if constexpr (type == GGML_TYPE_BF16) {
                return ggml_cuda_cast<float2>(v);
            } else {
                return make_float2(0.0f, 0.0f);
            }
        };

        const pack_t * xf_base = xf + ti * sram_stride;
        const pack_t * yf_base = yf + tj * sram_stride;
        constexpr bool dbl_buf_y = type != GGML_TYPE_F32;

        auto load_x = [&](pack_t * dst, const int i0, const int k0) {
            if constexpr (sram_padding == 0) {
                const int i = i0 + ti;
                ggml_cuda_memcpy_1<cpy_bytes>(dst, xf + ggml_cuda_mmq_swizzle<sram_stride, pack_t>(i * sram_stride + k0, i));
            } else {
                ggml_cuda_memcpy_1<cpy_bytes>(dst, xf_base + i0 * sram_stride + k0);
            }
        };
        auto load_y = [&](pack_t * dst, const int j0, const int k0) {
            if constexpr (sram_padding == 0) {
                const int j = j0 + tj;
                ggml_cuda_memcpy_1<cpy_bytes>(dst, yf + ggml_cuda_mmq_swizzle<sram_stride, pack_t>(j * sram_stride + k0, j));
            } else {
                ggml_cuda_memcpy_1<cpy_bytes>(dst, yf_base + j0 * sram_stride + k0);
            }
        };

#pragma unroll 4
        for (int k0 = 0; k0 < tile_ne_k; k0 += cpy_ne) {
            if constexpr (preconvert_f2) {
                alignas(cpy_bytes) pack_t y_raw[2][cpy_ne];
                if constexpr (dbl_buf_y) {
                    load_y(y_raw[0], 0, k0);
                }

                float2 x_f[I / tn_i][cpy_ne];
#pragma unroll
                for (int i0 = 0; i0 < I; i0 += tn_i) {
                    alignas(cpy_bytes) pack_t tmp[cpy_ne];
                    load_x(tmp, i0, k0);
#pragma unroll
                    for (int l = 0; l < cpy_ne; ++l) {
                        x_f[i0 / tn_i][l] = to_float2(tmp[l]);
                    }
                }

                int y_cur = 0;
#pragma unroll
                for (int j0 = 0; j0 < J; j0 += tn_j) {
                    const int y_nxt = y_cur ^ 1;
                    if constexpr (dbl_buf_y) {
                        if (j0 + tn_j < J) {
                            load_y(y_raw[y_nxt], j0 + tn_j, k0);
                        }
                    } else {
                        load_y(y_raw[0], j0, k0);
                    }
                    float2 y_f[cpy_ne];
#pragma unroll
                    for (int l = 0; l < cpy_ne; ++l) {
                        y_f[l] = to_float2(y_raw[dbl_buf_y ? y_cur : 0][l]);
                    }

#pragma unroll
                    for (int i0 = 0; i0 < I; i0 += tn_i) {
                        float * acc = &sum[(j0 / tn_j) * (I / tn_i) + i0 / tn_i];
#pragma unroll
                        for (int l = 0; l < cpy_ne; ++l) {
                            ggml_cuda_mad(*acc, x_f[i0 / tn_i][l], y_f[l]);
                        }
                    }
                    y_cur = y_nxt;
                }
            } else {
                alignas(cpy_bytes) pack_t y_val[dbl_buf_y ? 2 : 1][cpy_ne];
                if constexpr (dbl_buf_y) {
                    load_y(y_val[0], 0, k0);
                }

                alignas(cpy_bytes) pack_t x_val[I / tn_i][cpy_ne];
#pragma unroll
                for (int i0 = 0; i0 < I; i0 += tn_i) {
                    load_x(x_val[i0 / tn_i], i0, k0);
                }

                int y_cur = 0;
#pragma unroll
                for (int j0 = 0; j0 < J; j0 += tn_j) {
                    const int y_nxt = y_cur ^ 1;
                    if constexpr (dbl_buf_y) {
                        if (j0 + tn_j < J) {
                            load_y(y_val[y_nxt], j0 + tn_j, k0);
                        }
                    } else {
                        load_y(y_val[0], j0, k0);
                    }

#pragma unroll
                    for (int i0 = 0; i0 < I; i0 += tn_i) {
                        float * acc = &sum[(j0 / tn_j) * (I / tn_i) + i0 / tn_i];
#pragma unroll
                        for (int l = 0; l < cpy_ne; ++l) {
                            ggml_cuda_mad(*acc, x_val[i0 / tn_i][l], y_val[dbl_buf_y ? y_cur : 0][l]);
                        }
                    }
                    y_cur = y_nxt;
                }
            }
        }
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q4_0_q8_1(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int max_cpy     = ggml_cuda_get_max_cpy_bytes();
    constexpr int mcpy_int    = max_cpy / sizeof(int);
    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_ds = (const half2 *) y;

// #pragma unroll
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
        const int k0 = k00 + k01;

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;
                const int kyqs = QI8_1 * ((k01/2) / (QI8_1/2)) + (k01/2) % (QI8_1/2);

                int tmp0[4], tmp1[4];
#pragma unroll
                for (int l0 = 0; l0 < 4 / mcpy_int; ++l0) {
                    ggml_cuda_memcpy_1<max_cpy>(tmp0 + l0 * mcpy_int, &y_qs[j*MMQ_TILE_Y_K + kyqs + l0 * mcpy_int]);
                    ggml_cuda_memcpy_1<max_cpy>(tmp1 + l0 * mcpy_int, &y_qs[j*MMQ_TILE_Y_K + kyqs + QI4_0 + l0 * mcpy_int]);
                }

                int v[4];
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    v[l] = x_qs[i*sram_stride + k0/QR4_0 + l];
                }

                const float d4  = x_df[i*sram_stride + k0/(QR4_0*QI4_0)];
                const half2 ds8 = y_ds[j*MMQ_TILE_Y_K + k01/QI8_1];

                int sumi = 0;
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int vi0 = (v[l] >> 0) & 0x0F0F0F0F;
                    const int vi1 = (v[l] >> 4) & 0x0F0F0F0F;
                    sumi = ggml_cuda_dp4a(vi0, tmp0[l], sumi);
                    sumi = ggml_cuda_dp4a(vi1, tmp1[l], sumi);
                }

                const float2 ds8f = __half22float2(ds8);
                sum[j0/nwarps*I/warp_size + i0/warp_size] += d4 * (sumi * ds8f.x - 8.0f * ds8f.y);
            }
        }
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q4_1_q8_1(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int max_cpy     = ggml_cuda_get_max_cpy_bytes();
    constexpr int mcpy_int    = max_cpy / sizeof(int);
    const int   * x_qs = (const int   *) x;
    const half2 * x_dm = (const half2 *) x_qs + MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_ds = (const half2 *) y;

// #pragma unroll
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
        const int k0 = k00 + k01;

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;
                const int kyqs = QI8_1 * ((k01/2) / (QI8_1/2)) + (k01/2) % (QI8_1/2);

                int tmp0[4], tmp1[4];
#pragma unroll
                for (int l0 = 0; l0 < 4 / mcpy_int; ++l0) {
                    ggml_cuda_memcpy_1<max_cpy>(tmp0 + l0 * mcpy_int, &y_qs[j*MMQ_TILE_Y_K + kyqs + l0 * mcpy_int]);
                    ggml_cuda_memcpy_1<max_cpy>(tmp1 + l0 * mcpy_int, &y_qs[j*MMQ_TILE_Y_K + kyqs + QI4_1 + l0 * mcpy_int]);
                }

                int v[4];
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    v[l] = x_qs[i*sram_stride + k0/QR4_1 + l];
                }

                const half2 dm4 = x_dm[i*sram_stride + k0/(QR4_1*QI4_1)];
                const half2 ds8 = y_ds[j*MMQ_TILE_Y_K + k01/QI8_1];

                int sumi = 0;
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int vi0 = (v[l] >> 0) & 0x0F0F0F0F;
                    const int vi1 = (v[l] >> 4) & 0x0F0F0F0F;
                    sumi = ggml_cuda_dp4a(vi0, tmp0[l], sumi);
                    sumi = ggml_cuda_dp4a(vi1, tmp1[l], sumi);
                }

#ifdef FAST_FP16_AVAILABLE
                const float2 tmp = __half22float2(__hmul2(dm4, ds8));
                const float d4d8 = tmp.x;
                const float m4s8 = tmp.y;
#else
                const float2 dm4f = __half22float2(dm4);
                const float2 ds8f = __half22float2(ds8);
                const float d4d8 = dm4f.x * ds8f.x;
                const float m4s8 = dm4f.y * ds8f.y;
#endif // FAST_FP16_AVAILABLE

                sum[j0/nwarps*I/warp_size + i0/warp_size] += sumi * d4d8 + m4s8;
            }
        }
    }
}

template <ggml_type type, int J, bool fallback, mmq_q8_1_ds_layout ds_layout>
static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q8_0_q8_1(
    const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr data_layout input_layout = get_input_data_layout();
    typedef tile<16,  8, int, input_layout>        tile_A;
    typedef tile<16,  8, int, input_layout>        tile_B;
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + 2*MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;
    const half2 * y_ds = (const half2 *) y;

    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

#if defined(RDNA3)
    // On RDNA3 a fully unrolled k01 loop at J == 32 needs 256 VGPRs and spills to scratch: keep it rolled for J >= 32.
    constexpr int k01_unroll = J < 32 ? MMQ_TILE_NE_K/QI8_0 : 1;
#pragma unroll k01_unroll
#endif // defined(RDNA3)
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
        const int k0 = k00 + k01;

        tile_A A[ntx];
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            load_ldmatrix(A[n], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
            tile_B B;
            load_ldmatrix(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);

            float dB;
            const int j = j0 + tile_C::get_j(0);
            if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
                dB = y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
            } else {
                dB = __low2float(y_ds[j*MMQ_TILE_Y_K + k01/QI8_1]);
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    const int i = i0 + n*tile_A::I + tile_C::get_i(l);
                    const float dA = x_df[i*sram_stride + k0/QI8_0];
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += C.x[l]*dA*dB;
                }
            }
        }
    }
#elif defined(TURING_MMA_AVAILABLE)
    typedef tile<16, 8, int> tile_A;
    typedef tile< 8, 8, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + 2*MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;
    const half2 * y_ds = (const half2 *) y;

    tile_A A[ntx][MMQ_TILE_NE_K/QI8_0];
    float dA[ntx][tile_C::ne/2][MMQ_TILE_NE_K/QI8_0];

    const int i0 = (threadIdx.y/ntx)*rows_per_warp;

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            const int k0 = k00 + k01;

            load_ldmatrix(A[n][k01/QI8_0], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int l = 0; l < tile_C::ne/2; ++l) {
            const int i = i0 + n*tile_A::I + tile_C::get_i(2*l);

#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
                const int k0 = k00 + k01;

                dA[n][l][k01/QI8_0] = x_df[i*sram_stride + k0/QI8_0];
            }
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            tile_B B;
            float dB[tile_C::ne/2];

            load_generic(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K); // faster than load_ldmatrix

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int j = j0 + tile_C::get_j(l);

                if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
                    dB[l] =             y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
                } else {
                    dB[l] = __low2float(y_ds[j*MMQ_TILE_Y_K + k01/QI8_1]);
                }
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n][k01/QI8_0], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += C.x[l]*dA[n][l/2][k01/QI8_0]*dB[l%2];
                }
            }
        }
    }
#else
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int padding     = ggml_cuda_mmq_get_sram_padding(type, J, fallback, GGML_PREC_Q8);
    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + 2*MMQ_TILE_NE_K + (padding == 1 ? 0 : (threadIdx.x / 8) % 4);
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

// #pragma unroll
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;

                if constexpr (padding == 1) {
                    int sumi = 0;
#pragma unroll
                    for (int k2 = 0; k2 < QI8_0; ++k2) {
                        sumi = ggml_cuda_dp4a(
                            x_qs[i*sram_stride  +  k00 + k01 + k2],
                            y_qs[j*MMQ_TILE_Y_K + (k00 + k01 + k2) % MMQ_TILE_NE_K],
                            sumi);
                    }

                    sum[j0/nwarps*I/warp_size + i0/warp_size] += sumi
                        * x_df[i*sram_stride  +  (k00 + k01)/QI8_0]
                        * y_df[j*MMQ_TILE_Y_K + ((k00 + k01)/QI8_1) % (MMQ_TILE_NE_K/QI8_1)];
                } else {
                    int sumi = 0;
#pragma unroll
                    for (int k02 = 0; k02 < QI8_0; k02 += 4) {
                        const int k0 = k00 + k01 + k02;

                        int u[4];
                        int v[4];
                        ggml_cuda_memcpy_1<16>(u, x_qs + i*sram_stride  + k0);
                        ggml_cuda_memcpy_1<16>(v, y_qs + j*MMQ_TILE_Y_K + k0 % MMQ_TILE_NE_K);
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            sumi = ggml_cuda_dp4a(u[l], v[l], sumi);
                        }
                    }
                    const int k0 = k00 + k01;
                    sum[j0/nwarps*I/warp_size + i0/warp_size] += sumi * x_df[i*sram_stride + k0/QI8_0] * y_df[j*MMQ_TILE_Y_K + (k0/QI8_1) % (MMQ_TILE_NE_K/QI8_1)];
                }
            }
        }
    }
#endif // defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
}


template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q8_1_q8_1(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr data_layout input_layout = get_input_data_layout();
    typedef tile<16,  8, int, input_layout>        tile_A;
    typedef tile<16,  8, int, input_layout>        tile_B;
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const half2 * x_dm = (const half2 *) x_qs + 2*MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_dm = (const half2 *) y;

    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
        const int k0 = k00 + k01;

        tile_A A[ntx];
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            load_ldmatrix(A[n], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
            tile_B B;
            load_ldmatrix(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);

            const int j = j0 + tile_C::get_j(0);
            const float2 dsB = __half22float2(y_dm[j*MMQ_TILE_Y_K + k01/QI8_1]);

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    const int i = i0 + n*tile_A::I + tile_C::get_i(l);
                    float2 dmA = __half22float2(x_dm[i*sram_stride + k0/QI8_1]);
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += dmA.x*dsB.x*C.x[l];
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += dmA.y*dsB.y;
                }
            }
        }
    }
#elif defined(TURING_MMA_AVAILABLE)
    typedef tile<16,  8, int> tile_A;
    typedef tile< 8,  8, int> tile_B;
    typedef tile<16,  8, int> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const half2 * x_dm = (const half2 *) x_qs + 2*MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_dm = (const half2 *) y;

    tile_A   A[ntx][MMQ_TILE_NE_K/QI8_1];
    float2 dmA[ntx][tile_C::ne/2][MMQ_TILE_NE_K/QI8_1];

    const int i0 = (threadIdx.y/ntx)*rows_per_warp;

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
            const int k0 = k00 + k01;

            load_ldmatrix(A[n][k01/QI8_1], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int l = 0; l < tile_C::ne/2; ++l) {
            const int i = i0 + n*tile_A::I + tile_C::get_i(2*l);

#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
                const int k0 = k00 + k01;

                dmA[n][l][k01/QI8_1] = __half22float2(x_dm[i*sram_stride + k0/QI8_1]);
            }
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
            tile_B   B;
            float2 dsB[tile_C::ne/2];

            load_generic(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K); // faster than load_ldmatrix

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int j = j0 + tile_C::get_j(l);

                dsB[l] = __half22float2(y_dm[j*MMQ_TILE_Y_K + k01/QI8_1]);
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n][k01/QI8_1], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += dmA[n][l/2][k01/QI8_1].x*dsB[l%2].x*C.x[l];
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += dmA[n][l/2][k01/QI8_1].y*dsB[l%2].y;
                }
            }
        }
    }
#else
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int padding     = ggml_cuda_mmq_get_sram_padding(type, J, fallback, GGML_PREC_Q8);

    const int   * x_qs = (const int   *) x;
    const half2 * x_dm = (const half2 *) x_qs + 2*MMQ_TILE_NE_K + (padding == 1 ? 0 : (threadIdx.x / 8) % 4);
    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_ds = (const half2 *) y;

// #pragma unroll
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;

                int sumi = 0;
                if constexpr (padding == 1) {
#pragma unroll
                    for (int k2 = 0; k2 < QI8_1; ++k2) {
                        sumi = ggml_cuda_dp4a(
                            x_qs[i*sram_stride  +  k00 + k01 + k2],
                            y_qs[j*MMQ_TILE_Y_K + (k00 + k01 + k2) % MMQ_TILE_NE_K],
                            sumi);
                    }
                } else {
#pragma unroll
                    for (int k02 = 0; k02 < QI8_1; k02 += 4) {
                        const int k0 = k00 + k01 + k02;

                        int u[4];
                        int v[4];
                        ggml_cuda_memcpy_1<16>(u, x_qs + i*sram_stride  + k0);
                        ggml_cuda_memcpy_1<16>(v, y_qs + j*MMQ_TILE_Y_K + k0 % MMQ_TILE_NE_K);
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            sumi = ggml_cuda_dp4a(u[l], v[l], sumi);
                        }
                    }
                }

                const int k0 = k00 + k01;
                const half2 dm = x_dm[i*sram_stride  + k0/QI8_1];
                const half2 ds = y_ds[j*MMQ_TILE_Y_K + k01/QI8_1];
#ifdef FAST_FP16_AVAILABLE
                const float2 tmp = __half22float2(__hmul2(dm, ds));
                const float d8d8 = tmp.x;
                const float m8s8 = tmp.y;
#else
                const float2 dmf = __half22float2(dm);
                const float2 dsf = __half22float2(ds);
                const float d8d8 = dmf.x * dsf.x;
                const float m8s8 = dmf.y * dsf.y;
#endif // FAST_FP16_AVAILABLE
                sum[j0/nwarps*I/warp_size + i0/warp_size] += sumi*d8d8 + m8s8;
            }
        }
    }
#endif // defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
}

// Used for Q3_K, IQ2_S, and IQ2_XS:
template <ggml_type type, int J, bool fallback, ggml_prec prec_src1> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q8_0_16_q8_1(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr data_layout input_layout = get_input_data_layout();
    typedef tile<16,  4, int, input_layout>        tile_A;
    typedef tile<16,  4, int, input_layout>        tile_B;
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, prec_src1);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, prec_src1);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + MMQ_TILE_NE_K*2;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 4) {
        const int k0 = k00 + k01;

        tile_A A[ntx];
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            load_ldmatrix(A[n], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
            tile_B B;
            load_ldmatrix(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);

            const int j = j0 + tile_C::get_j(0);
            const float dB = y_df[j*MMQ_TILE_Y_K + k01/QI8_1];

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    const int i = i0 + n*tile_C::I + tile_C::get_i(l);
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += C.x[l] * x_df[i*sram_stride + k0/4] * dB;
                }
            }
        }
    }
#elif defined(TURING_MMA_AVAILABLE)

    typedef tile<16, 4, int> tile_A;
    typedef tile<16, 8, int> tile_A_8;
    typedef tile< 8, 4, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, prec_src1);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, prec_src1);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + MMQ_TILE_NE_K*2;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

    const int i0 = (threadIdx.y / ntx) * (ntx*tile_A::I);

    tile_A  A[ntx][8];
    float  dA[ntx][tile_C::ne/2][8];

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 8) {
            const int k0 = k00 + k01;

            load_ldmatrix(((tile_A_8 *) A[n])[k01/8], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int l = 0; l < tile_C::ne/2; ++l) {
            const int i = i0 + n*tile_C::I + tile_C::get_i(2*l);

#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 4) {
                const int k0 = k00 + k01;

                dA[n][l][k01/4] = x_df[i*sram_stride + k0/4];
            }
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            tile_B B[2];
            float dB[tile_C::ne/2];

            // Here load_generic is faster than load_ldmatrix.
            load_generic(B[0], y_qs + j0*MMQ_TILE_Y_K + (k01 + 0),         MMQ_TILE_Y_K);
            load_generic(B[1], y_qs + j0*MMQ_TILE_Y_K + (k01 + tile_B::J), MMQ_TILE_Y_K);

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int j = j0 + tile_C::get_j(l);

                dB[l] = y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C[2];
                mma(C[0], A[n][k01/4 + 0], B[0]);
                mma(C[1], A[n][k01/4 + 1], B[1]);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += dB[l%2]*(C[0].x[l]*dA[n][l/2][k01/4 + 0] + C[1].x[l]*dA[n][l/2][k01/4 + 1]);
                }
            }
        }
    }
#else
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int padding     = ggml_cuda_mmq_get_sram_padding(type, J, fallback, GGML_PREC_Q8);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + 2*MMQ_TILE_NE_K + (padding == 1 ? 0 : (threadIdx.x / 8) % 4);
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

// #pragma unroll
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
        const int k0 = k00 + k01;

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;

                float sumf = 0.0f;
#pragma unroll
                for (int k02 = 0; k02 < QI8_0; k02 += QI8_0/2) {
                    int sumi = 0;
                    if constexpr (padding == 1) {
#pragma unroll
                        for (int l = 0; l < QI8_0/2; ++l) {
                            sumi = ggml_cuda_dp4a(
                                x_qs[i*sram_stride  + k0  + k02 + l],
                                y_qs[j*MMQ_TILE_Y_K + k01 + k02 + l],
                                sumi);
                        }
                    } else {
                        int u[4];
                        int v[4];
                        ggml_cuda_memcpy_1<16>(u, x_qs + i*sram_stride  + k0  + k02);
                        ggml_cuda_memcpy_1<16>(v, y_qs + j*MMQ_TILE_Y_K + k01 + k02);
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            sumi = ggml_cuda_dp4a(u[l], v[l], sumi);
                        }
                    }
                    sumf += sumi * x_df[i*sram_stride + (k0 + k02)/(QI8_0/2)];
                }
                sum[j0/nwarps*I/warp_size + i0/warp_size] += sumf * y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
            }
        }
    }
#endif // AMD_MFMA_AVAILABLE || AMD_WMMA_AVAILABLE
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q6_K_q8_1(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr data_layout input_layout = get_input_data_layout();
    typedef tile<16,  4, int, input_layout>        tile_A;
    typedef tile<16,  4, int, input_layout>        tile_B;
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + MMQ_TILE_NE_K*2;
    const int   * x_sc = (const int   *) x_df + MMQ_TILE_NE_K/QI6_K;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 4) {
        const int k0 = k00 + k01;

        tile_A A[ntx];
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            load_ldmatrix(A[n], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
            tile_B B;
            load_ldmatrix(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);

            const int j = j0 + tile_C::get_j(0);
            const float dB = y_df[j*MMQ_TILE_Y_K + k01/QI8_1];

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    const int i = i0 + n*tile_C::I + tile_C::get_i(l);
                    const int8_t * sc = (const int8_t *) (x_sc + i*sram_stride + k00/16);
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += C.x[l] * sc[k01/4] * x_df[i*sram_stride] * dB;
                }
            }
        }
    }
#elif defined(TURING_MMA_AVAILABLE)

    typedef tile<16, 4, int> tile_A;
    typedef tile< 8, 4, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + MMQ_TILE_NE_K*2;
    const int   * x_sc = (const int   *) x_df + MMQ_TILE_NE_K/QI6_K;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

    const int i0 = (threadIdx.y / ntx) * (ntx*tile_A::I);

    tile_A   A[ntx][8];
    int    scA[ntx][tile_C::ne/2][8];
    float   dA[ntx][tile_C::ne/2];

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 8) {
            const int k0 = k00 + k01;

            load_ldmatrix(A[n][k01/4 + 0], x_qs + (i0 + n*tile_A::I)*sram_stride + (k0 + 0),         sram_stride);
            load_ldmatrix(A[n][k01/4 + 1], x_qs + (i0 + n*tile_A::I)*sram_stride + (k0 + tile_A::J), sram_stride);
        }

#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 16) {
            const int k0 = k00 + k01;

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int i = i0 + n*tile_C::I + tile_C::get_i(2*l);

                const int      sc_packed = x_sc[i*sram_stride + k0/16];
                const int8_t * sc        = (const int8_t *) &sc_packed;

#pragma unroll
                for (int ksc = 0; ksc < sizeof(int); ++ksc) {
                    scA[n][l][k01/4 + ksc] = sc[ksc];
                }
            }
        }

#pragma unroll
        for (int l = 0; l < tile_C::ne/2; ++l) {
            const int i = i0 + n*tile_C::I + tile_C::get_i(2*l);

            dA[n][l] = x_df[i*sram_stride];
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
        float tmp[ntx][tile_C::ne] = {{0.0f}};

#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 8) {
            tile_B B[2];
            float dB[tile_C::ne/2];

            // Here load_generic is faster than load_ldmatrix.
            load_generic(B[0], y_qs + j0*MMQ_TILE_Y_K + 0         + k01, MMQ_TILE_Y_K);
            load_generic(B[1], y_qs + j0*MMQ_TILE_Y_K + tile_B::J + k01, MMQ_TILE_Y_K);

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int j = j0 + tile_C::get_j(l);

                dB[l] = y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C[2];
                mma(C[0], A[n][k01/4 + 0], B[0]);
                mma(C[1], A[n][k01/4 + 1], B[1]);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    tmp[n][l] += (C[0].x[l]*scA[n][l/2][k01/4 + 0] + C[1].x[l]*scA[n][l/2][k01/4 + 1])*dB[l%2];
                }
            }
        }

#pragma unroll
        for (int n = 0; n < ntx; ++n) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                sum[(j0/tile_C::J + n)*tile_C::ne + l] += tmp[n][l]*dA[n][l/2];
            }
        }
    }
#else
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int padding     = ggml_cuda_mmq_get_sram_padding(type, J, fallback, GGML_PREC_Q8);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) (x_qs + 2*MMQ_TILE_NE_K) + (padding == 1 ? 0 : (threadIdx.x / 8) % 4);
    const int   * x_sc = (const int   *) (x_qs + 2*MMQ_TILE_NE_K + MMQ_TILE_NE_K/QI6_K) + (padding == 1 ? 0 : (threadIdx.x / 8) % 4);
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

// #pragma unroll
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 2*QI8_1) {
        const int k0 = k00 + k01;

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;

                const int sc_packed = x_sc[i*sram_stride + k0/16];
                const int8_t * sc_reg = (const int8_t *) &sc_packed;

                float sumf_d = 0.0f;
#pragma unroll
                for (int k02 = 0; k02 < 2*QI8_1; k02 += 8) {
                    int sumi_d[2] = {0, 0};
                    if constexpr (padding == 1) {
#pragma unroll
                        for (int s = 0; s < 2; ++s) {
#pragma unroll
                            for (int l = 0; l < 4; ++l) {
                                sumi_d[s] = ggml_cuda_dp4a(
                                    x_qs[i*sram_stride  + k0  + k02 + 4*s + l],
                                    y_qs[j*MMQ_TILE_Y_K + k01 + k02 + 4*s + l],
                                    sumi_d[s]);
                            }
                        }
                    } else {
#pragma unroll
                        for (int s = 0; s < 2; ++s) {
                            int u[4];
                            int v[4];
                            ggml_cuda_memcpy_1<16>(u, x_qs + i*sram_stride  + k0  + k02 + 4*s);
                            ggml_cuda_memcpy_1<16>(v, y_qs + j*MMQ_TILE_Y_K + k01 + k02 + 4*s);
#pragma unroll
                            for (int l = 0; l < 4; ++l) {
                                sumi_d[s] = ggml_cuda_dp4a(u[l], v[l], sumi_d[s]);
                            }
                        }
                    }
                    sumf_d += y_df[j*MMQ_TILE_Y_K + (k01 + k02)/QI8_1] * (sc_reg[k02/4 + 0]*sumi_d[0] + sc_reg[k02/4 + 1]*sumi_d[1]);
                }
                sum[j0/nwarps*I/warp_size + i0/warp_size] += x_df[i*sram_stride] * sumf_d;
            }
        }
    }
#endif // AMD_MFMA_AVAILABLE || AMD_WMMA_AVAILABLE
}

// ---------------------------------------------------------------------------------------------

// Shared MMA kernel for MXFP4 and NVFP4 on Blackwell.
// Both quantizations encode values as e2m1 (FP4) and produce one uint32 scale per
// m16n8k64 MMA call; only the PTX kind (scale_vec::2X ue8m0 vs scale_vec::4X ue4m3)
// and the per-type stride constant differ.
template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_fp4_fp4(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {

    typedef tile<16, 8, int>   tile_A;
    typedef tile<8,  8, int>   tile_B;
    typedef tile<16, 8, float> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q4);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q4);
    constexpr int ntx           = rows_per_warp / tile_C::I;
    constexpr int nfrags        = MMQ_TILE_NE_K / tile_A::J;

    y += (threadIdx.y % ntx) * (tile_C::J * MMQ_TILE_Y_K);

    const int *      x_qs = (const int *) x;
    const uint32_t * x_sc = (const uint32_t *) (x_qs + 2 * MMQ_TILE_NE_K);
    const int *      y_qs = (const int *) y + 4;
    const uint32_t * y_sc = (const uint32_t *) y;

    // 2 threads per quad supply the packed scale register to the block_scale MMA,
    // see https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-block-scaling
    const int tidx_A = threadIdx.x / 4 + (threadIdx.x % 2) * 8;
    const int tidx_B = threadIdx.x / 4;
    const int i0     = (threadIdx.y / ntx) * rows_per_warp;

    tile_A   A[ntx][nfrags];
    uint32_t scaleA[ntx][nfrags];

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int frag = 0; frag < nfrags; ++frag) {
            const int k0 = k00 + frag * tile_A::J;
            load_ldmatrix(A[n][frag], x_qs + (i0 + n * tile_A::I) * sram_stride + k0, sram_stride);
            scaleA[n][frag] = x_sc[(i0 + n * tile_A::I + tidx_A) * sram_stride + k0 / tile_A::J];
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx * tile_C::J) {
        tile_B   B[nfrags];
        uint32_t scaleB[nfrags];

#pragma unroll
        for (int frag = 0; frag < nfrags; ++frag) {
            const int k0 = frag * tile_B::J;
            load_generic(B[frag], y_qs + j0 * MMQ_TILE_Y_K + k0, MMQ_TILE_Y_K);
            scaleB[frag] = y_sc[(j0 + tidx_B) * MMQ_TILE_Y_K + frag];
        }

#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            // accumulate in place into the output sum array
            tile_C & C = *reinterpret_cast<tile_C *>(sum + (j0 / tile_C::J + n) * tile_C::ne);
#pragma unroll
            for (int frag = 0; frag < nfrags; ++frag) {
                mma_block_scaled_fp4<type>(C, A[n][frag], B[frag], scaleA[n][frag], scaleB[frag]);
            }
        }
    }
}

