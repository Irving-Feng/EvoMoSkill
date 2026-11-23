"""EvoMoSkill configuration."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class EvoMoSkillConfig:

    skillopt_dir: str = ""
    split_dir: str = ""
    seen_split_dir: str = ""
    alfworld_data: str = ""
    out_root: str = ""


    bench: str = "alfworld"

    sb_data_root: str = ""
    sb_max_turns: int = 30
    sb_use_eval_feedback: bool = True

    sw_step_limit: int = 100
    sw_max_valid_actions: int = 20


    target_model: str = "qwen3-32b"
    optimizer_model: str = "gpt-5.6-sol"
    target_base_url: str = "http://localhost:8000/v1"
    optimizer_base_url: str = ""
    target_api_key: str = ""
    optimizer_api_key: str = ""
    target_max_tokens: int = 16000
    optimizer_max_tokens: int = 16000
    target_timeout: int = 900
    optimizer_timeout: int = 900
    enable_thinking: bool = False


    kmax: int = 7





    m_birth: int = 4
    m_gate: int = 4
    K_system: int = 32


    guard_high_traffic: bool = True



    guard_min_hits: int = 50
    merge_into_survivor: bool = True



    auto_retire_zero_hit: bool = True




    skip_teach_zero_hit: bool = True



    gate_per_type: bool = True


    per_type_tol_tasks: int = 1
    select_by_residual: bool = True




    coverage_every: int = 4

    birth_overlap_threshold: float = 0.35







    guaranteed_teach: bool = False





    teach_trigger_recurring: int = 2


    teach_trigger_regression: bool = True

    teach_robustness_hunt: bool = False




    robustness_wins_per_channel: int = 2



    routed_shrink_guard_ratio: float = 0.6






    num_epochs: int = 15
    batch_size: int = 32
    discovery_budget: int = 8
    q_channels: int = 2
    b_min: int = 3
    alpha: float = 0.5
    gate_tasks_per_candidate: int = 6
    anchor_tasks: int = 8
    audit_every: int = 4
    early_stop_patience: int = 5








    gate_confidence: float = 0.70
    beta_token: float = 1e-6



    kappa_expert: float = 0.005
    neg_xfer_cap: int = 5



    max_steps: int = 50





    teacher_mode: str = "reference_plan"
    teacher_rollout_max_steps: int = 50
    teacher_rollout_threshold: float = 0.5









    teacher_trajectory_mining: bool = False

    max_teacher_rollouts_per_family: int = 5









    ood_probe: bool = False
    ood_probe_pool_size: int = 12
    ood_probe_per_check: int = 5


    ood_regression_threshold: int = 2


    router_mode: str = "llm"
    router_cache: bool = True


    max_lessons_per_task: int = 4
    max_new_candidates_per_epoch: int = 1
    teach_max_tokens: int = 16000
    edit_budget: int = 4






    shared_max_chars: int = 5500



    routed_max_chars: int = 2400







    compact_on_overflow: bool = True


    dedup_patches: bool = True




    routed_hard_cap_ratio: float = 1.5






    anti_prime_lint: bool = True







    use_slow_update: bool = True









    slow_update_every: int = 3
    slow_update_samples: int = 12




    gate_local_family_subset: bool = True




    gate_local_family_n: int = 8
    gate_local_extra_n: int = 8
    gate_baseline_cache: bool = True






    gate_fused: bool = True




    gate_baseline_memo: bool = True


    gate_stage1_z: float = 1.645


    gate_stage1_commit_neg_xfer: int = 2

    gate_stage1_reject_hard_drop: int = 4

    gate_stage1_reject_neg_xfer: int = 6

    gate_partial_max_confirm: int = 1




    gate_case_level: bool = True


    gate_min_net_gain: int = 2


    gate_family_regress_budget: int = 0


    gate_reg_cap: int = 2



    guard_per_family: int = 3



    gate_stage1_min_net_gain: int = 2


    gate_bloat_reject_ratio: float = 1.5


    gate_bloat_min_net_gain: int = 3

    teach_stall_freeze: int = 3




    slow_update_gated: bool = True




    workers: int = 32

    max_api_workers: int = 48
    analyst_workers: int = 48








    p34_gate: bool = False
    gate_temperature: float | None = None



    router_temperature: float | None = None

    gate_trials_k: int = 1


    gate_calibrate: bool = False



    tau_family: float = 2.0


    rho_family: float = 1.0

    tau_global: float = 3.0
    rho_global: float = 2.0
    family_min_stable_fix: int = 1




    family_floor: int = 4

    repair_queue: bool = True

    repair_max_rounds: int = 3

    compress_after_accept: bool = True
    compress_trigger_ratio: float = 1.5

    compress_target_ratio: float = 1.25



    channel_rollback: bool = True


    rollback_patience: int = 2
    mechanic_lint: bool = True



    evidence_review: bool = True


    teach_retry_max: int = 2





    evomoskill_v4: bool = False
    attribution: bool = True



    attribution_llm: bool = True

    capability_ledger: bool = True

    attribution_early_stop: bool = True

    attr_stop_patience: int = 2

    birth_queue: bool = True




    birth_max_rounds: int = 3
    birth_cooldown_epochs: int = 3





    birth_routability_min: int = 6

    birth_ab_gate: bool = True



    cold_start_sequenced: bool = True


    family_section_lane: bool = True



    routing_card_lane: bool = True

    diagnosis_briefs: bool = True


    genre_template: bool = True


    target_annotation: bool = True


    anti_repeat_guard: bool = True


    anti_repeat_ngram: float = 0.6
    wip_base: bool = True



    wip_stall_rewrite: int = 3

    diagnosis_elimination: bool = True


    candidate_archive: bool = True

    family_section_markers: tuple = ("<!-- FAMILY_SECTION {fam} -->",
                                     "<!-- END_FAMILY_SECTION {fam} -->")











    apprentice_ratchet: bool = False
    ratchet_birth: bool = True


    ratchet_polish: bool = True



    causal_confirm: bool = True






    write_after_measure: bool = True




    rotating_measure: bool = True


    ratchet_trials_k: int = 3
    ratchet_shared_k: int = 2
    ratchet_anchor_n: int = 8

    ratchet_rotating_n: int = 8
    ratchet_shared_n: int = 24
    ratchet_hygiene_n: int = 8

    two_obj_birth_cap: int = 3


    two_obj_teacher_path_b: bool = True


    apprentice_demote_patience: int = 2



    v5_polish_priority_window: int = 2




    v5_shared_crossfamily_scope: bool = True





    v5_circuit_epoch: int = 5



    v5_circuit_min_experts: int = 3
    v5_circuit_min_families: int = 2





    v6_sweep: bool = False
    v6_perspectives: int = 3
    v6_seeds_per_perspective: int = 2
    v6_final_top: int = 1

    v6_shared_variants: int = 3
    v6_screen_margin: float = 1.0


    v6_ratchet_tau: float = 2.0


    ratchet_min_stable_fix: int = 0



    calib_adaptive_ratchet_tau: bool = False



    ratchet_tau_calib_factor: float = 1.0
    ratchet_tau_override: float | None = None



    react_format_retries: int = 5




    detox_skill_text: bool = True




    transform_adjective_guard: bool = True





    finals_three_groups: bool = True



    ratchet_rotating_b_n: int = 8

    ood_probe_source: str = "holdout_split"




    holdout_split_dir: str = ""

    hardcode_lint: bool = True








    screen_grid_align: bool = True
    screen_joint_when_saturated: bool = True


    screen_admit_ties: int = 1





    feedback_per_task_detail: bool = True

    teach_empty_retry: bool = True


    teach_empty_retry_max: int = 2
    endpoint_preflight: bool = True





    teacher_traj_merge: bool = True



    traj_tail_excerpt: bool = True







    finals_sequential: bool = True



    finals_seq_band: float = 3.0
    finals_seq_extra_k: int = 2
    finals_sign_consistency: float = 0.67


    baseline_anchor: str = "max"



    birth_scoring: str = "routed_attributed"




    birth_capture_floor: float = 0.6



    nav_number_lint: bool = True



    shared_fallback_evidence: bool = True



    stagnation_boost: bool = True




    stagnation_epochs: int = 4
    route_card_stats: bool = True


    vacuum_fallback: bool = True


    router_allow_abstain: bool = False





    router_min_confidence: float = 0.0






    no_card_families: list = field(default_factory=list)






    hygiene_steal_adjudicate: bool = False





    screen_mix_failures: float = 0.0








    shared_abstain_gate: bool = False






    sb_teacher_contrast: bool = False





    noaction_diagnosis: bool = False




    card_content_check: bool = False





    rescue_min_stable_fix: int = 0













    sb_patch_evolution: bool = False





    sb_seed_manual: str = ""

    sb_gate_from_val: bool = False



    sb_best_checkpoint: bool = False



    sb_gate_hygiene: bool = False



    sb_failure_typing: bool = False


    sb_manual_first: bool = False


    sb_hard_mining: bool = False



    sb_hard_mining_winrate: float = 0.85
    sb_patches_per_epoch: int = 3
    sb_gate_min_margin: int = 1

    sb_gate_max_harm: int = 2
    sb_patch_max_chars: int = 1200
    sb_mining_max_tasks: int = 8
    sb_gate_train_evidence: bool = False
















    sb_gate_pool: str = "val"





    sb_gate_train_items: int = 48
    sb_gate_min_margin_combined: int = 3


    sb_delivery_gate: bool = False







    sb_seed_playoff: bool = False
    sb_seed_playoff_manual: str = ""
    sb_rejection_memory: bool = False



    sb_rejection_memory_max: int = 20
    sb_dedup_merge: bool = False



    sb_dedup_jaccard: float = 0.6
    sb_patch_examples: bool = False





    sb_patch_example_max_chars: int = 500
    sb_patch_clusters: bool = False






    sb_v5_failure_buckets: bool = False



    sb_v5_early_stop: bool = False



    sb_none_value_subtyping: bool = False




    sb_gate_detail_persist: bool = False



    sb_mining_exclude_holdout: bool = True







    sb_teacher_samples: int = 1













    sb_dual_subset_gate: bool = False





    sb_template_bank: str = ""

    sb_template_proposals: bool = False




    sb_template_max_chars: int = 2000









    v10_teacher_signal: bool = False




    capability_ledger_ttl: int = 2
    capability_ledger_require_expert: bool = True


    v10_screen_feedback: bool = True


    v10_feedback_response_required: bool = True


    v10_rejected_window: int = 24

    v10_partial_traj_pairs: bool = True


    v10_family_demo_fallback: bool = True



    v10_anchor_digest: bool = True



    v10_anchor_leak_lint: bool = True


    v10_change_summary_required: bool = True


    v10_behavioral_dedup: bool = True




    v10_diagnosis_driven_perspectives: bool = True




    v10_cap_compress: bool = True






    v10_anchor_suspect_delta: float = 1.5



    zero_growth_stop: bool = True

    zero_growth_patience: int = 2
    auto_eval_on_stop: bool = True


    birth_idle_skip: bool = True








    v11_coverage_first: bool = False

    v11_force_birth_retry: bool = True



    v11_zero_growth_cover_guard: bool = True


    v11_scoped_causal_check: bool = True



    v11_capability_fuse: bool = True




    v11_capability_fuse_epochs: int = 2
    v11_capability_fuse_min_failures: int = 3



    v11_measure_rotation: bool = True
    v11_measure_rotb_reserve: int = 2





    v11_ood_veto: bool = True



    v11_fresh_confirm: bool = True



    v11_fresh_confirm_n: int = 6

    v11_scene_lint: bool = True








    v11_deidentified_feedback: bool = True






    v11_fix_traj_wiring: bool = True


    v11_dedup_judge_fix: bool = True



    v11_selfreport_refuse: bool = True


    v11_router_cache_invalidate: bool = True

    v11_measure_fresh_route: bool = True








    v12_measure_upgrade: bool = False






    v12_full_pool_measure: bool = True





    v12_tau_floor: bool = True






    v12_ood_probe_v2: bool = True
    v12_ood_probe_k: int = 3
    v12_ood_stable_reg_min: int = 2
    v12_ood_margin_veto: float = -2.0




    v12_behavioral_feedback: bool = True




    v12_behavior_min_tasks: int = 2




    v12_polish_guarantee: bool = True



    v12_polish_teacher_retries: int = 2



    v13_attr_family_field: bool = False



    v13_failure_census: bool = False


    v13_shared_tie_accept: bool = False


    v13_evaltemp_confirm: bool = False

    v13_evaltemp: float = 0.7
    v13_genre_sections: bool = False





    history_length: int = 2



    v14_poison_lint: bool = False


    v14_evaltemp_rescue: bool = False


    v14_rescue_budget: int = 2


    v14_search_priors: bool = False
    v14_search_priors_path: str = ""
    v14_nearghost_guard: bool = False


    v14_two_obj_discipline: bool = False







    v15_violation_scan: bool = False




    v15_shared_section_lane: bool = False



    v15_violation_brief: bool = False


    v15_compliance_scale: bool = False



    v15_compliance_drop_min: float = 0.3

    v15_ood_recheck: bool = False










    qa_boundary_attribution: bool = False




    qa_boundary_f1_floor: float = 0.5
    qa_goldform_brief: bool = False


    qa_hardcode_lint: bool = False




    qa_section_inject: bool = False




    qa_margin_gate: bool = False




    qa_gate_sign_min: float = 0.8
    qa_gate_max_stable_reg: int = 1
    qa_success_mining: bool = False











    qa_paired_flip_gate: bool = False






    qa_flip_min_net: int = 1
    qa_flip_max_harm: int = 2
    qa_family_scoped_gate: bool = False




    qa_shared_pool_from_val: bool = False




    qa_slot_first: bool = False


    qa_output_checklist: bool = False



    qa_precedents: bool = False




    qa_precedents_max_per_family: int = 3
    qa_precedents_max_card_chars: int = 600
    qa_precedents_max_attempts: int = 3











    qa_family_pool_from_val: bool = False




    qa_family_pool_val_cap: int = 64

    qa_screen_val_n: int = 24

    qa_screen_playoff: bool = False


    qa_screen_playoff_band: float = 1.0

    qa_screen_playoff_extra_cap: int = 96
    qa_flip_ratio_fuse: bool = False





    qa_flip_max_harm_ratio: float = 0.06
    qa_flip_cured_ratio: float = 2.0
    qa_hardcode_lint_v2: bool = False


    qa_library_cleanse: bool = False




    qa_precedents_f4_mine: bool = False



    qa_val_guard: bool = False




    qa_val_guard_every: int = 4
    qa_val_guard_k: int = 3
    qa_val_guard_drop: float = 2.0



    qa_cleanse_drop_mode: bool = False




    qa_rule_audit: bool = False




    qa_rule_audit_max_units: int = 6
    qa_form_precedents: bool = False





    qa_form_precedents_every: int = 6
    qa_form_precedents_max_items: int = 120
    qa_form_precedents_min_f1: float = 0.5
    qa_form_precedents_family: str = "qa_other"


    eval_workers: int = 32
    eval_max_api_workers: int = 32
    eval_max_steps: int = 50
    eval_max_tokens: int = 16000
    seed: int = 42


    smoke: bool = False
    log_level: str = "INFO"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def kmax_bound(self, train_size: int) -> int:
        """§9.2: Kmax <= min(K_system, floor(|D_build|/(m_birth+m_gate)))."""
        import math
        denom = max(self.m_birth + self.m_gate, 1)
        return int(min(self.K_system, self.kmax, math.floor(train_size / denom)))

    def z_score(self) -> float:

        table = {0.50: 0.000, 0.60: 0.253, 0.70: 0.524, 0.80: 1.282,
                 0.85: 1.440, 0.90: 1.645, 0.95: 1.960, 0.99: 2.576}
        return table.get(round(self.gate_confidence, 2), 0.524)
