// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Internal launchers for Hy4.1 Host-KV HQ8-like-A (int8 + 2xFP16 scales) kernels.
#pragma once

#include "kernels/common/core_common.cuh"
#include "onecat/ops_hy41_host_kv.h"

namespace onecat {
namespace hy41_hq8 {

OnecatStatus launch_seed(const OnecatHy41HostKvDesc& d, cudaStream_t cu_stream);
OnecatStatus launch_scatter(const OnecatHy41HostKvDesc& d, int32_t layer,
                            const half* src, const int32_t* slot_mapping,
                            int32_t num_tokens, int32_t allow_hot,
                            cudaStream_t cu_stream);
OnecatStatus launch_gather(const OnecatHy41HostKvDesc& d, int32_t layer,
                           const int32_t* block_table, half* out,
                           int32_t seq_len, int32_t start_pos,
                           cudaStream_t cu_stream);
OnecatStatus launch_gather_sparse(const OnecatHy41HostKvDesc& d, int32_t layer,
                                  const int32_t* block_table,
                                  const int32_t* positions, half* out,
                                  int32_t count, cudaStream_t cu_stream);
OnecatStatus launch_export_page(const OnecatHy41HostKvDesc& d, int32_t block_id,
                                void* dst_host_page, cudaStream_t cu_stream);
OnecatStatus launch_import_page(const OnecatHy41HostKvDesc& d, int32_t block_id,
                                const void* src_host_page,
                                cudaStream_t cu_stream);

}  // namespace hy41_hq8
}  // namespace onecat
