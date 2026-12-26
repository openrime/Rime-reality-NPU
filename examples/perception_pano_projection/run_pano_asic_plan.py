# SPDX-License-Identifier: Apache-2.0
"""End-to-end Panoramic Projection (`OP22`) ASIC Schedule & Post-Silicon Bring-Up Demonstration."""
from __future__ import annotations

import json

from opennpu.lowering.panoramic_asic import (
    build_jepa360_panoramic_erp_schedule,
    build_pano_post_silicon_bringup_plan,
    build_pano_surround_6view_schedule,
    lower_custom_lens_to_coarse_mesh_16x16,
)


def main() -> None:
    jepa_plan = build_jepa360_panoramic_erp_schedule(hw_profile="asic_n12_700m")
    surround_plan = build_pano_surround_6view_schedule(hw_profile="asic_n6_1ghz")
    bringup = build_pano_post_silicon_bringup_plan(hw_profile="asic_n12_700m")
    ds_mesh, _ = lower_custom_lens_to_coarse_mesh_16x16("double_sphere", src_h=1280, src_w=1280)

    print(json.dumps({
        "jepa360_erp_n12": {
            "recipe": jepa_plan.recipe_name,
            "src_nv12_hw": jepa_plan.src_nv12_hw,
            "erp_hw": jepa_plan.erp_hw,
            "pano_cfg16_hex": hex(jepa_plan.pano_cfg16),
            "op22_words": list(jepa_plan.op22_pano_payload[:11]),
            "l2_erp_rgb8_kb": round(jepa_plan.l2_erp_rgb8_bytes / 1024.0, 1),
            "ddr_display_nv12_kb": round(jepa_plan.ddr_display_nv12_bytes / 1024.0, 1),
            "l2_zero_spill": jepa_plan.l2_fits_without_ddr_spill,
            "zero_syscall_umq_sqe_64b_hex": jepa_plan.umq_pano_sqe_64b_hex,
            "perf_estimate": jepa_plan.perf_estimate,
        },
        "pano_surround_6view_n6": {
            "recipe": surround_plan.recipe_name,
            "src_erp_nv12_hw": surround_plan.src_erp_nv12_hw,
            "view_hw": surround_plan.view_hw,
            "num_views": surround_plan.num_views,
            "l2_all_views_rgb8_mb": round(surround_plan.l2_all_views_rgb8_bytes / 1048576.0, 2),
            "ddr_display_nv12_mb": round(surround_plan.ddr_display_nv12_bytes / 1048576.0, 2),
            "bf16_ratio": surround_plan.precision_contract["bf16_ratio"],
            "perf_estimate": surround_plan.perf_estimate,
        },
        "post_silicon_nv12_bringup": {
            "pano_cfg16_hex": bringup["pano_cfg16_hex"],
            "nv12_output_ddr_bytes": bringup["nv12_output_ddr_bytes"],
            "symmem_passed": bringup["symmem_report"]["passed"],
            "output_ddr_100pct_written": bringup["symmem_report"]["output_ddr_100pct_written"],
        },
        "doublesphere_extensibility_mesh_bytes": len(ds_mesh),
    }, indent=2))


if __name__ == "__main__":
    main()
