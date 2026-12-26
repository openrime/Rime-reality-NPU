/* SPDX-License-Identifier: Apache-2.0
 *
 * Rime-reality-NPU On-Chip RV32IMC Firmware & User-Mode Doorbell Shared Wire-ABI.
 *
 * 100% Apache-2.0 clean-room ABI shared across:
 *   1. On-chip RV32IMC Autonomous Scheduler Firmware (`runtime/firmware/opennpu_rv32_fw.c`)
 *   2. RTL Hardware Sequencer & Doorbell (`rtl/control/opennpu_rv32imc_sched_uc.sv`,
 *      `rtl/control/opennpu_doorbell_sqcq.sv`)
 *   3. Host User-Mode Zero-Syscall SQ/CQ HAL (`runtime/hal/opennpu_umq.h`)
 *   4. Python Compiler Whole-Graph Plan Exporter (`python/opennpu/isa/graph_plan.py`)
 */
#ifndef OPENNPU_FW_ABI_H
#define OPENNPU_FW_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Whole-Graph Autonomous Schedule Binary (`graph_plan.bin`) Header Constants */
#define OPENNPU_GRAPH_PLAN_MAGIC       0x47525048u /* "GRPH" little-endian */
#define OPENNPU_GRAPH_PLAN_VERSION     1u

/* Job Types (`sqe.w[0][7:0]`) */
#define OPENNPU_JOB_STATIC_VISION      1u /* Multi-stage ResNet / MobileCLIP / ZipDepth / DINOv3 / VGGT */
#define OPENNPU_JOB_RAFT_FLOW          2u /* RAFT 2D GridSample (OP18) + ConvGRU dynamic loop + OP19 */
#define OPENNPU_JOB_GEMMA_PLE_DECODE   3u /* Gemma 4 E2B / 4B / 1.5B multi-token PLE + Core 1 PG */
#define OPENNPU_JOB_PANO_VISION        4u /* OP22 NV12->Phase-Aligned RGB8 Pano Warp + NV12 DDR Writeback + ViT */

/* Panoramic Projection (`OP22`) 16-bit Configuration Bitfields (`sqe.w[1][31:16]`) */
#define OPENNPU_PANO_TGT_ERP            0u
#define OPENNPU_PANO_TGT_PINHOLE        1u
#define OPENNPU_PANO_TGT_UNIFIED_SPHERE 2u
#define OPENNPU_PANO_TGT_COARSE_MESH    3u /* Post-silicon / DoubleSphere 16x16 control-mesh extension */

#define OPENNPU_PANO_LENS_ERP             0u
#define OPENNPU_PANO_LENS_EQUIDISTANT     1u
#define OPENNPU_PANO_LENS_EXT_SLOT        2u /* Reserved lens extension slot (DoubleSphere via mesh/hook) */
#define OPENNPU_PANO_LENS_MEI             3u
#define OPENNPU_PANO_LENS_PINHOLE_RADTAN  4u
#define OPENNPU_PANO_LENS_OMNI_RADTAN_PRO 6u

#define OPENNPU_PANO_SRC_NV12_BT601       0u /* Unified projector input: NV12 (YUV420) BT.601 */
#define OPENNPU_PANO_SRC_NV12_BT709       1u /* Unified projector input: NV12 (YUV420) BT.709 */

#define OPENNPU_PANO_ONCHIP_RGB8          0u /* Phase-aligned resampled RGB8 -> L2/L1 */
#define OPENNPU_PANO_ONCHIP_NORM_INT8     1u /* Phase-aligned RGB8 + ImageNet Norm INT8 -> L2/L1 */
#define OPENNPU_PANO_ONCHIP_NORM_Q88      2u /* Phase-aligned RGB8 + ImageNet Norm Q8.8/BF16 -> L2/L1 */

#define OPENNPU_PANO_CFG_DUAL_EYE         (1u << 12)
#define OPENNPU_PANO_CFG_WRITE_ONCHIP     (1u << 13)
#define OPENNPU_PANO_CFG_WRITE_DDR_NV12   (1u << 14)
#define OPENNPU_PANO_CFG_WRAP_X           (1u << 15)

#define OPENNPU_PANO_PACK_CFG16(tgt, lens, sfmt, dfmt, flags) \
    ((uint16_t)(((uint32_t)(tgt) & 0x7u) | (((uint32_t)(lens) & 0x7u) << 3) | \
                (((uint32_t)(sfmt) & 0x7u) << 6) | (((uint32_t)(dfmt) & 0x7u) << 9) | \
                ((uint32_t)(flags) & 0xF000u)))

/* Priority Classes (`sqe.w[0][15:8]`) - Dual-queue hardware preemption (`0/1` > `>=2`) */
#define OPENNPU_PRIO_ISP_HARD_RT       0u /* Camera ISP / VIO frame-sync direct hardware trigger */
#define OPENNPU_PRIO_VISION_RT         1u /* Real-time perception (preempts background VLM!) */
#define OPENNPU_PRIO_VLM_BG            2u /* Background multimodal VLM/LLM prefill & decode */

/* Completion Status Codes (`cqe.w[0][23:16]`) */
#define OPENNPU_CQE_STATUS_OK              0u
#define OPENNPU_CQE_STATUS_PREEMPTED_YIELD 1u /* Cleanly yielded at VLM token boundary for Vision RT */
#define OPENNPU_CQE_STATUS_ERR_BAD_PLAN    2u

/* Doorbell User-Mode MMIO Register Offsets (matches `opennpu_doorbell_sqcq.sv`) */
#define OPENNPU_DB_REG_SQ_BASE_LO          0x00u
#define OPENNPU_DB_REG_SQ_BASE_HI          0x04u
#define OPENNPU_DB_REG_CQ_BASE_LO          0x08u
#define OPENNPU_DB_REG_CQ_BASE_HI          0x0Cu
#define OPENNPU_DB_REG_RING_MASK           0x10u
#define OPENNPU_DB_REG_SQ_TAIL_DOORBELL    0x14u
#define OPENNPU_DB_REG_CQ_HEAD_ACK         0x18u
#define OPENNPU_DB_REG_IRQ_COALESCE        0x1Cu
#define OPENNPU_DB_REG_STATUS              0x20u /* RO: [15:0]=sq_head, [31:16]=cq_tail */

/* On-Chip RV32IMC Tightly-Coupled Local MMIO Map (internal to NPU control island) */
#define OPENNPU_RV32_ITCM_BASE             0x00000000u /* 16 KiB Zero-TDP SP SRAM */
#define OPENNPU_RV32_DTCM_BASE             0x10000000u /* 16 KiB Zero-TDP SP SRAM */
#define OPENNPU_RV32_CSR_BASE              0x40000000u /* Local SQ/CQ pop/push & HW CmdQueue FIFO */

/* 64-Byte (512-bit) Lock-Free Submission Queue Entry (SQE) */
typedef struct opennpu_umq_sqe {
    uint32_t w[16];
} opennpu_umq_sqe_t;

/* 32-Byte (256-bit) Lock-Free Completion Queue Entry (CQE) */
typedef struct opennpu_umq_cqe {
    uint32_t w[8];
} opennpu_umq_cqe_t;

/* 64-Byte `graph_plan.bin` File Header */
typedef struct opennpu_graph_plan_hdr {
    uint32_t magic;               /* OPENNPU_GRAPH_PLAN_MAGIC ("GRPH") */
    uint16_t version;             /* OPENNPU_GRAPH_PLAN_VERSION (1) */
    uint8_t  job_type;            /* OPENNPU_JOB_* */
    uint8_t  prio_class;          /* OPENNPU_PRIO_* */
    uint8_t  core1_pg_sleep;      /* 1 = Sleep Core 1 (PD_CORE1) during execution */
    uint8_t  mmu_ctx_default;     /* Default Seg-MMU context slot (0..3) */
    uint16_t num_stages;          /* Total stages or Transformer layers */
    uint16_t iters_or_tokens;     /* RAFT ConvGRU iterations or default VLM token batch */
    uint16_t pages_per_stage;     /* 4 KB instruction pages per stage */
    uint32_t c0_table_base_va;    /* Core 0 stage-0 instruction table VA */
    uint32_t c1_table_base_va;    /* Core 1 stage-0 instruction table VA */
    uint64_t ext_base_pa;         /* 40-bit PLE table or Correlation base PA */
    uint32_t ple_layer_stride;    /* Bytes per layer in PLE table (or RAFT queries) */
    uint16_t ple_row_bytes;       /* Bytes per token row in PLE table */
    uint16_t reserved0;
    uint32_t l1_sram_offset;      /* 24-bit L1 scratchpad destination offset */
    uint32_t stage_desc_count;    /* Number of 32B `opennpu_graph_stage_desc_t` entries following */
    uint32_t plan_crc32;          /* Integrity tag over stage descriptors */
    uint32_t reserved1[3];
} opennpu_graph_plan_hdr_t;

/* 32-Byte Per-Stage Autonomous Schedule Descriptor inside `graph_plan.bin` */
typedef struct opennpu_graph_stage_desc {
    uint8_t  core_mask;           /* bit0=Core0, bit1=Core1 */
    uint8_t  dma_async_opcode;    /* 0=none, 17=PLE_GATHER, 18=GRIDSAMPLE_2D, 19=UNFOLD_3X3, 22=PANO_PROJECT */
    uint8_t  dma_mcast_mode;      /* 0=Core0, 1=Core1, 2=Broadcast both cores */
    uint8_t  barrier_after;       /* 1=Insert dual-core + DMA barrier after stage */
    uint16_t pages;               /* Instruction table pages */
    uint16_t loop_iters;          /* >1 wraps stage in Hardware CmdQueue LOOP_BEGIN..LOOP_END */
    uint32_t c0_va;               /* Core 0 instruction table VA */
    uint32_t c1_va;               /* Core 1 instruction table VA */
    uint64_t dma_ext_pa;          /* Optional async DMA physical address */
    uint32_t dma_l1_dst;          /* Optional async DMA L1 destination */
    uint32_t dma_len_or_queries;  /* Optional async DMA transfer bytes or query count */
} opennpu_graph_stage_desc_t;

#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(opennpu_umq_sqe_t) == 64u, "SQE must be 64 bytes");
_Static_assert(sizeof(opennpu_umq_cqe_t) == 32u, "CQE must be 32 bytes");
_Static_assert(sizeof(opennpu_graph_plan_hdr_t) == 64u, "Graph plan header must be 64 bytes");
_Static_assert(sizeof(opennpu_graph_stage_desc_t) == 32u, "Graph stage descriptor must be 32 bytes");
#endif

#ifdef __cplusplus
}
#endif

#endif /* OPENNPU_FW_ABI_H */
