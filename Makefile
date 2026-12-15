UV ?= uv
VENV ?= .venv
PYTHON ?= $(shell if [ -x $(VENV)/bin/python ]; then echo $(VENV)/bin/python; else echo python3; fi)
NATIVE_PACKAGES := packages/fast-shared packages/fast-bge-small packages/fast-embeddinggemma-2 packages/fast-gemma4 packages/fast-decision-models packages/fast-pplx

GATEWAY_WORKER_TEST := packages/fast-shared/tests/test_gateway_worker_live_hw.py
SHARED_NO_MLX_TESTS := packages/fast-shared/tests/test_reapo_suites_cpu.py \
	packages/fast-search/tests/test_retrieval_fp16_rerank_cpu.py \
	packages/fast-search/tests/test_potas_retrieval_wiring_cpu.py \
	packages/fast-search/tests/test_ey7s_ux5e_retrieval_cpu.py \
	packages/fast-search/tests/test_fast_search_isolation_cpu.py \
	packages/fast-search/tests/test_sparse_inverted_index_cpu.py \
	packages/fast-shared/tests/test_fs_r3b0_y64s_cpu.py \
	packages/fast-shared/tests/test_sparseup_cpu.py

.PHONY: uv-sync hw-check gpu-queue-status worker-status native clean setup guard spill-guard test-cpu test-cpu-pausable test-hw test-gateway-worker bench-hardest bench-hardest-vs-stock bench-text-2m bench-text-2m-vs-stock bench-medium-2m bench-medium-2m-vs-stock bench-long-context bench-long-context-fast bench-ocr-hard-fast bench-ocr-hard bench-gov-ocr bench-gov-ocr-fast bench-qwen4-hard bench-qwen4-fast sync sync-check sync-clean-check leak-check bench-dev bench-showcase

uv-sync:
	$(UV) sync --extra dev

PACKAGES ?= bge-small
SERVE_ARGS ?=

# Resolve setup aliases before installing anything. The gateway needs fast-worker
# to recognize the GPU reservation held by its own job.
.PHONY: build serve
build:
	@set -e; \
	case "$(PACKAGES)" in *[![:space:],]*) ;; *) echo "Specify PACKAGES or omit it for bge-small" >&2; exit 2 ;; esac; \
	packages=$$($(PYTHON) -c 'import sys; from scripts.setup_all import parse_packages_arg; print(*parse_packages_arg(sys.argv[1]))' "$(PACKAGES)"); \
	set -- --package fast-worker; \
	for pkg in $$packages; do set -- "$$@" --package "fast-$$pkg"; done; \
	UV_PROJECT_ENVIRONMENT="$(VENV)" $(UV) sync --python 3.13 --inexact "$$@"
	"$(VENV)/bin/python" scripts/setup_all.py --packages "$(PACKAGES)"

serve:
	"$(VENV)/bin/full-silicon" serve $(SERVE_ARGS)

hw-check:
	$(PYTHON) -c "from fast_shared.hw_check import main; raise SystemExit(main())"

gpu-queue-status:
	$(PYTHON) scripts/gpu_queue.py status

worker-status:
	$(PYTHON) -m fast_worker.cli status

native: hw-check
	@for pkg in $(NATIVE_PACKAGES); do \
		echo "==> Building native targets in $$pkg"; \
		$(MAKE) -C $$pkg PYTHON="$(abspath $(PYTHON))" native || exit 1; \
	done

clean:
	@for pkg in $(NATIVE_PACKAGES); do \
		$(MAKE) -C $$pkg clean; \
	done

SETUP_ARGS ?=

setup:
	$(PYTHON) scripts/setup_all.py $(SETUP_ARGS)

FAST_IR_GUARD ?= $(shell if [ -x .venv/bin/fast-ir-guard ]; then echo .venv/bin/fast-ir-guard; else echo fast-ir-guard; fi)

guard:
	$(FAST_IR_GUARD) --strict-bool-mask --coreml \
		packages/fast-search/src packages/fast-search/tests \
		packages/fast-shared/src packages/fast-shared/tests \
		packages/fast-shared/skills/apple-silicon-ml-optimizer/scripts \
		packages/fast-bge-small/src packages/fast-bge-small/tests packages/fast-bge-small/scripts \
		packages/fast-embeddinggemma-2/src packages/fast-embeddinggemma-2/tests packages/fast-embeddinggemma-2/scripts \
		packages/fast-gemma4/src packages/fast-gemma4/tests packages/fast-gemma4/scripts \
		packages/fast-gpt-oss/src packages/fast-gpt-oss/tests \
		packages/fast-pplx/src packages/fast-pplx/tests packages/fast-pplx/scripts \
		packages/fast-qwen3/src packages/fast-qwen3/tests \
		packages/fast-qwen4/src packages/fast-qwen4/tests \
		packages/fast-ocr/src packages/fast-ocr/tests \
		packages/fast-decision-models/src packages/fast-decision-models/tests packages/fast-decision-models/scripts \
		packages/fast-worker/src packages/fast-worker/tests \
		packages/fast-agent/src packages/fast-agent/tests \
		scripts tests
	$(PYTHON) -m pytest -q packages/fast-shared/tests/test_ir_dtype_guard_cpu.py -k test_clean_pass_on_fast_repos

spill-guard:
	$(PYTHON) scripts/spill_guard.py --baseline configs/metal_spill_baseline.json --jobs 8

test-cpu: hw-check
	@set +e; \
	rc1a=0; rc1b=0; rc2=0; rc3=0; rc4=0; rc5=0; rc6=0; \
	echo "==> [test-cpu 1a/7] shared / decision / emb2 / gpt-oss CPU suites"; \
	NO_PROXY=127.0.0.1,localhost http_proxy= https_proxy= HTTP_PROXY= HTTPS_PROXY= $(PYTHON) -m pytest -v \
		packages/fast-shared/tests/test_ir_dtype_guard_cpu.py \
		packages/fast-shared/tests/test_argmax_cpu.py \
		packages/fast-shared/tests/test_fast_shared.py \
		packages/fast-shared/tests/test_fast_shared_hoisted_cpu.py \
		packages/fast-shared/tests/test_gdn_chunkwise_wy_cpu.py \
		packages/fast-shared/tests/test_gdn_tree_wy_cpu.py \
		packages/fast-shared/tests/test_grammar_deepcopy_cpu.py \
		packages/fast-shared/tests/test_grammar_unordered_keys_cpu.py \
		packages/fast-shared/tests/test_gaad_zero_clone_grammar_cpu.py \
		packages/fast-shared/tests/test_gaad_ovis_qwen4_mtp_cpu.py \
		packages/fast-shared/tests/test_gemma4_vision_cpu.py \
		packages/fast-shared/tests/test_outcome_eval_cpu.py \
		packages/fast-shared/tests/test_evidence_cpu.py \
		packages/fast-shared/tests/test_qualification_cpu.py \
		packages/fast-qwen4/tests/test_codec_execution_cpu.py \
		packages/fast-shared/tests/test_parity_gate_v2_cpu.py \
		packages/fast-shared/tests/test_ppi_metrics_cpu.py \
		packages/fast-shared/tests/test_reapo_harness_cpu.py \
		packages/fast-shared/tests/test_qwen35_vision_cpu.py \
		packages/fast-shared/tests/test_qwen35_vision_accel_cpu.py \
		packages/fast-shared/tests/test_runtime_lessons_cpu.py \
		packages/fast-shared/tests/test_parquet_pipeline_v2_cpu.py \
		packages/fast-shared/tests/test_croq_extractconf_cpu.py \
		packages/fast-shared/tests/test_croq_online_group_cpu.py \
		packages/fast-shared/tests/test_croq_selective_risk_cpu.py \
		packages/fast-shared/tests/test_ane_ffn_cpu.py \
		packages/fast-shared/tests/test_ane_hadamard_cpu.py \
		packages/fast-shared/tests/test_v23_track_b_cpu.py \
		packages/fast-shared/tests/test_rd_winners_cpu.py \
		packages/fast-shared/tests/test_bench_memory.py \
		packages/fast-shared/tests/test_bench_symlink_expand_cpu.py \
		packages/fast-shared/tests/test_hw_check_apple11_cpu.py \
		packages/fast-shared/tests/test_bench_substrate_w10_cpu.py \
		packages/fast-shared/tests/test_hybrid_rerank_cpu.py \
		packages/fast-search/tests/test_hybrid_native_bm25_cpu.py \
		packages/fast-search/tests/test_hybrid_scope_cpu.py \
		packages/fast-shared/tests/test_tmm_cc_fusion_cpu.py \
		packages/fast-shared/tests/test_maxsim_genrm_cpu.py \
		packages/fast-shared/tests/test_metal_mpp_int8_cpu.py \
		packages/fast-shared/tests/test_e8_lattice_cpu.py \
		packages/fast-shared/tests/test_e8_compand_cpu.py \
		packages/fast-shared/tests/test_e8_wxgd_nax_cpu.py \
		packages/fast-shared/tests/test_weighted_cvp_cpu.py \
		packages/fast-shared/tests/test_xor_trellis_cpu.py \
		packages/fast-shared/tests/test_xort3_metal_cpu.py \
		packages/fast-shared/tests/test_l5_lattice_cpu.py \
		packages/fast-shared/tests/test_l5_wxgd_nax_cpu.py \
		packages/fast-shared/tests/test_l5_esam_dual_grid_cpu.py \
		packages/fast-shared/tests/test_l5_io_cpu.py \
		packages/fast-shared/tests/test_agrapa_eprocess_cpu.py \
		packages/fast-shared/tests/test_extractconf_telemetry_and_spans_cpu.py \
		packages/fast-shared/tests/test_proud_oas_cpu.py \
		packages/fast-decision-models/tests/test_oas_woodbury_router_cpu.py \
		packages/fast-shared/tests/test_vpack_l5_compand_cpu.py \
		packages/fast-search/tests/test_vpack_l5_qtiled_cpu.py \
		packages/fast-shared/tests/test_fs_fecx_cpu.py \
		packages/fast-search/tests/test_cpu_vqtbl_vpack_cpu.py \
		packages/fast-search/tests/test_fp16_fp32_topk_cpu.py \
		packages/fast-search/tests/test_linux_x64_multi_isa_cpu.py \
		packages/fast-search/tests/test_ivf_fastscan_and_cpu_encode_cpu.py \
		packages/fast-search/tests/test_bm25_maxscore_and_mmap_text_cpu.py \
		packages/fast-search/tests/test_vpack_osq_cpu.py \
		packages/fast-search/tests/test_vpack_query_cone_proj_cpu.py \
		packages/fast-search/tests/test_vpack_ivf_steal_promotions_cpu.py \
		packages/fast-search/tests/test_vpack_adaptive_rescore_cpu.py \
		packages/fast-shared/tests/test_eg2_cpu_query_cpu.py \
		packages/fast-shared/tests/test_gpu_queue_cpu.py \
		packages/fast-shared/tests/test_worker_hooks_and_parity_cpu.py \
		packages/fast-shared/tests/test_embedding_rank_cpu.py \
		packages/fast-gpt-oss/tests/test_h1w7_nax_mxfp4_and_hydragen_cpu.py \
		packages/fast-shared/tests/test_hutchinson_kkt_calibrator_cpu.py \
		packages/fast-shared/tests/test_gptq_and_mixed_bit_calibrator_cpu.py \
		packages/fast-shared/tests/test_moe_router_preprocess_cpu.py \
		packages/fast-shared/tests/test_moe_qmv_and_mixed_prefill_cpu.py \
		packages/fast-shared/tests/test_moe_router_metal_cpu.py \
		packages/fast-shared/tests/test_kv_decode_metal_and_window.py \
		packages/fast-shared/tests/test_kv_b_gt_8_cpu.py \
		packages/fast-shared/tests/test_qsa_indexer_32b_batched_cpu.py \
		packages/fast-shared/tests/test_wave2_steals_cpu.py \
		packages/fast-shared/tests/test_decontaminate_cpu.py \
		packages/fast-shared/tests/test_exact_linear_r8_cpu.py \
		packages/fast-shared/tests/test_kv_sketch_d512_cpu.py \
		packages/fast-shared/tests/test_l5_metal_cpu.py \
		packages/fast-shared/tests/test_outcome_eval_lock_cpu.py \
		packages/fast-shared/tests/test_ptq_freerun_cpu.py \
		packages/fast-shared/tests/test_proud_e2e_wiring_cpu.py \
		packages/fast-shared/tests/test_refspec_bridge_cpu.py \
		packages/fast-shared/tests/test_sampling_fastpath_cpu.py \
		packages/fast-shared/tests/test_step1_cpu_search_and_pareto_wiring_cpu.py \
		packages/fast-shared/tests/test_step2_kv_wiring_cpu.py \
		packages/fast-shared/tests/test_step5_lattice_wcvp_xort_wiring_cpu.py \
		packages/fast-shared/tests/test_subspace_adapter_cpu.py \
		packages/fast-shared/tests/test_vpack_engine_wiring_cpu.py \
		packages/fast-shared/tests/test_vpack_dc_maxsim_cpu.py \
		packages/fast-shared/tests/test_vpack_v3_cpu.py \
		packages/fast-search/tests/test_maxsim_fastscan_codecs_cpu.py \
		packages/fast-shared/tests/test_fs_76s4_maxsim_4bq_fp16_siftmax_cpu.py \
		packages/fast-shared/tests/test_wave4_moe_qmv_mixed_cpu.py \
		packages/fast-shared/tests/test_wave5_gptq_fp16_scales_cpu.py \
		packages/fast-shared/tests/test_hardening_fixes_cpu.py \
		packages/fast-shared/tests/test_calibrator_pad_anchor_cpu.py \
		packages/fast-shared/tests/test_power_planner_and_gcd_cpu.py \
		packages/fast-shared/tests/test_omx_xort32_cpu.py \
		packages/fast-shared/tests/test_hessian_calibrator_cpu.py \
		packages/fast-shared/tests/test_safetensors_bijection_cpu.py \
		packages/fast-shared/tests/test_coding_eval_cpu.py \
		packages/fast-shared/tests/test_mlx_air_fingerprint_cpu.py \
		packages/fast-gpt-oss/tests/test_gpt_oss_omx_xort32_cpu.py \
		packages/fast-qwen4/tests/test_qwen4_omx_xort_cpu.py \
		packages/fast-gemma4/tests/test_gemma4_num_experts_qmv_cpu.py \
		tests/test_ldlq_control_and_fixtures_cpu.py \
		packages/fast-shared/tests/test_rushton_mm_allocator_cpu.py \
		packages/fast-shared/tests/test_revchol_ldlq_cpu.py \
		packages/fast-shared/tests/test_bucketable_linear_and_shape_manifest_cpu.py \
		packages/fast-shared/tests/test_slc_and_domain_batching_cpu.py \
		packages/fast-shared/tests/test_rco_multibudget_cpu.py \
		packages/fast-qwen4/tests/test_qwen4_16gb_residency_cpu.py \
		packages/fast-shared/tests/test_ficg_dead_channels_cpu.py \
		packages/fast-shared/tests/test_cold_head_l7rs_cpu.py \
		packages/fast-shared/tests/test_cold_head_perm_surv_cpu.py \
		packages/fast-shared/tests/test_uma_candidate_head_cpu.py \
		packages/fast-shared/tests/test_agx_telemetry_cpu.py \
		packages/fast-shared/tests/test_anthropic_api_cpu.py \
		packages/fast-shared/tests/test_hw_bench_cli_cpu.py \
		packages/fast-shared/tests/test_idle_evict_cpu.py \
		packages/fast-shared/tests/test_idle_evict_prefix_relay_cpu.py \
		packages/fast-shared/tests/test_loomkv_prefix_disk_cpu.py \
		packages/fast-shared/tests/test_openai_server_upgrades_cpu.py \
		packages/fast-shared/tests/test_unified_gateway_and_protocols_cpu.py \
		packages/fast-shared/tests/test_batch_journal_cpu.py \
		packages/fast-shared/tests/test_batch_identity_cpu.py \
		packages/fast-shared/tests/test_batch_recovery_cpu.py \
		packages/fast-shared/tests/test_batch_worker_cpu.py \
		packages/fast-shared/tests/test_batch_resident_cpu.py \
		packages/fast-shared/tests/test_batch_cache_cpu.py \
		packages/fast-shared/tests/test_batch_placement_cpu.py \
		packages/fast-shared/tests/test_batch_templates_cpu.py \
		packages/fast-shared/tests/test_batch_bind_cpu.py \
		packages/fast-shared/tests/test_batch_dispatch_cancel_cpu.py \
		packages/fast-shared/tests/test_batch_jobs_cpu.py \
		packages/fast-shared/tests/test_batch_group_runner_cpu.py \
		packages/fast-shared/tests/test_batch_scheduling_cpu.py \
		packages/fast-shared/tests/test_batch_lab_cpu.py \
		packages/fast-shared/tests/test_benchmark_batch_groups_cpu.py \
		packages/fast-shared/tests/test_benchmark_batch_resident_cpu.py \
		packages/fast-shared/tests/test_batch_width_cpu.py \
		packages/fast-shared/tests/test_gateway_reservation_cpu.py \
		packages/fast-shared/tests/test_prefix_disk_cpu.py \
		packages/fast-shared/tests/test_prefix_pinning_cpu.py \
		packages/fast-shared/tests/test_rolling_prefix_and_radixflow_cpu.py \
		packages/fast-shared/tests/test_rolling_server_cpu.py \
		packages/fast-shared/tests/test_self_consistency_cpu.py \
		packages/fast-shared/tests/test_server_session_wired_cpu.py \
		packages/fast-shared/tests/test_babp_server_gateway_parity_cpu.py \
		packages/fast-shared/tests/test_suffix_drafter_cpu.py \
		packages/fast-shared/tests/test_e8_l5_hot_zero_spill_cpu.py \
		packages/fast-shared/tests/test_e8_lattice_b8_fix_cpu.py \
		packages/fast-shared/tests/test_fast_worker_telemetry_parity_cpu.py \
		packages/fast-shared/tests/test_governor_tlbi_cpu.py \
		packages/fast-shared/tests/test_hist11_reuse_sites_cpu.py \
		packages/fast-shared/tests/test_hot_path_zero_spill_cpu.py \
		packages/fast-shared/tests/test_kv_decode_zero_spill_cpu.py \
		packages/fast-shared/tests/test_kv_defer_seal_cpu.py \
		packages/fast-shared/tests/test_kv_sketch_batched_b_gt_1_cpu.py \
		packages/fast-shared/tests/test_l5_d8_g128_4bpw_cpu.py \
		packages/fast-shared/tests/test_l5_d8_mt_lut_and_encoder_cpu.py \
		packages/fast-shared/tests/test_l5_d8_nax_cpu.py \
		packages/fast-shared/tests/test_l5_metal_b8_fix_cpu.py \
		packages/fast-shared/tests/test_mesc_pruner_cpu.py \
		packages/fast-shared/tests/test_mol_rms_norm_bf16_cpu.py \
		packages/fast-shared/tests/test_multimodal_server_and_pipeline_cpu.py \
		packages/fast-search/tests/test_potas_cpu.py \
		packages/fast-shared/tests/test_rht128_state_codec_cpu.py \
		packages/fast-shared/tests/test_spill_guard_cpu.py \
		packages/fast-shared/tests/test_spill_guard_precision_cpu.py \
		packages/fast-shared/tests/test_statetier_pfxs_cpu.py \
		packages/fast-shared/tests/test_subspace_clamp_bf16_cpu.py \
		packages/fast-shared/tests/test_suffix_cascade_hoist_cpu.py \
		packages/fast-shared/tests/test_topk_metal_cpu.py \
		packages/fast-shared/tests/test_uma_headrows_candidate_cpu.py \
		packages/fast-shared/tests/test_weighted_cvp_l5_fast_cpu.py \
		packages/fast-shared/tests/test_worktree_artifact_resolution_cpu.py \
		packages/fast-shared/tests/test_l8nf_const_device_and_4fkm_cpu.py \
		packages/fast-shared/tests/test_should_force_fused_d256_sdpa_cpu.py \
		packages/fast-shared/tests/test_e8_l5_zero_gather_const_device_cpu.py \
		packages/fast-shared/tests/test_gdn_tree_wy_opa7_cpu.py \
		packages/fast-shared/tests/test_moe_bt4_and_collision_gate_cpu.py \
		packages/fast-shared/tests/test_native_coreml_neon_and_ane_plans_cpu.py \
		packages/fast-shared/tests/test_safetensors_stream_cpu.py \
		packages/fast-shared/tests/test_qy8z_metal_kernels_cpu.py \
		packages/fast-shared/tests/test_qsa_composed_batched_cpu.py \
		packages/fast-shared/tests/test_gdn_cache_unified_cpu.py \
		packages/fast-shared/tests/test_ae3e_memory_lifecycle_cpu.py \
		packages/fast-shared/tests/test_ahy3_vlm_escalation_cpu.py \
		packages/fast-shared/tests/test_ahy3_doc_hygiene_and_confidence_cpu.py \
		packages/fast-shared/tests/test_rf66_eden_scale_cpu.py \
		packages/fast-shared/tests/test_kv_sinks_and_mmap_embed_cpu.py \
		packages/fast-shared/tests/test_1pnn_grammar_mtp_unification_cpu.py \
		packages/fast-shared/tests/test_yoiv_partc_topk_grammar_mc_cpu.py \
		packages/fast-shared/tests/test_6n66_uma_fallback_and_batched_topk_cpu.py \
		packages/fast-shared/tests/test_a5v7_ignore_eos_all4_cpu.py \
		packages/fast-shared/tests/test_io_hygiene_and_pressure_evict_cpu.py \
		packages/fast-decision-models/tests/test_constraints_cpu.py \
		packages/fast-decision-models/tests/test_genrm_rk3_audit_mode_cpu.py \
		packages/fast-decision-models/tests/test_kev_gdn_wy_dispatch_cpu.py \
		packages/fast-decision-models/tests/test_fewshot_router_cpu.py \
		packages/fast-decision-models/tests/test_genrm_prefix_tree_cpu.py \
		packages/fast-decision-models/tests/test_packet_detector_cpu.py \
		packages/fast-decision-models/tests/test_step4_decision_wiring_cpu.py \
		packages/fast-decision-models/tests/test_tail_triage_cpu.py \
		packages/fast-decision-models/tests/test_decision_models_cpu.py \
		packages/fast-decision-models/tests/test_cli_rk3_audit_and_defaults_cpu.py \
		packages/fast-decision-models/tests/test_genrm_scorer_cpu.py \
		packages/fast-decision-models/tests/test_genrm_choice_rerank_cpu.py \
		packages/fast-decision-models/tests/test_genrm_choice_e6tn_cpu.py \
		packages/fast-decision-models/tests/test_fs_4b1t_decision_neg_inf_masks_cpu.py \
		packages/fast-decision-models/tests/test_two_level_calibration_cpu.py \
		packages/fast-decision-models/tests/test_reward_model_cpu.py \
		packages/fast-decision-models/tests/test_calibration_cascade_cpu.py \
		packages/fast-decision-models/tests/test_calibration_pac_cpu.py \
		packages/fast-decision-models/tests/test_pareto_ltt_fst_cpu.py \
		packages/fast-decision-models/tests/test_prefix_tree_cpu.py \
		packages/fast-decision-models/tests/test_prefix_tree_rollback_cpu.py \
		packages/fast-decision-models/tests/test_review_queue_cpu.py \
		packages/fast-decision-models/tests/test_laya_worktree_and_ane_fallback_cpu.py \
		packages/fast-embeddinggemma-2/tests/test_emb2_ane_fallback_guard_cpu.py \
		packages/fast-embeddinggemma-2/tests/test_emb2_q512_qr_cpu.py \
		packages/fast-embeddinggemma-2/tests/test_emb2_res_rms_cpu.py \
		packages/fast-embeddinggemma-2/tests/test_emb2_vision_cpu.py \
		packages/fast-embeddinggemma-2/tests/test_emb2_thread_local_stats_cpu.py \
		packages/fast-gpt-oss/tests/test_fast_gpt_oss.py \
		packages/fast-gpt-oss/tests/test_loop_abort_cpu.py \
		packages/fast-gpt-oss/tests/test_router_precision_guard_cpu.py \
		packages/fast-gpt-oss/tests/test_v23_track_c_gpt_oss_regressions.py \
		packages/fast-gpt-oss/tests/test_wave7_reserve_and_prefix_tree_cpu.py \
		packages/fast-gpt-oss/tests/test_prefix_disk_gpt_oss_cpu.py \
		packages/fast-gpt-oss/tests/test_serve_rolling_sse_gpt_oss_cli_cpu.py \
		packages/fast-gpt-oss/tests/test_tnko_moe_128e_hydragen_splitk_cpu.py \
		packages/fast-gpt-oss/tests/test_gpt_oss_packager_cpu.py \
		packages/fast-gpt-oss/tests/test_packager_streaming_cpu.py \
		packages/fast-gpt-oss/tests/test_gpt_oss_120b_model_cpu.py \
		packages/fast-gpt-oss/tests/test_gpt_oss_rolling_and_swa_chunk_cpu.py \
		packages/fast-gpt-oss/tests/test_gpt_oss_120b_engine_cli_cpu.py \
		-k "not mpp_matmul and not _gpu"; \
	rc1a=$$?; \
	echo "==> [test-cpu 1b/7] qwen3 / qwen4 / ocr / gemma4 / repo CPU suites"; \
	NO_PROXY=127.0.0.1,localhost http_proxy= https_proxy= HTTP_PROXY= HTTPS_PROXY= $(PYTHON) -m pytest -v \
		packages/fast-qwen3/tests/test_fast_qwen3_cpu.py \
		packages/fast-qwen3/tests/test_fast_qwen3_gdn_state_cpu.py \
		packages/fast-qwen3/tests/test_qwen3_engine_raw_decode_cpu.py \
		packages/fast-qwen3/tests/test_qwen3_batched_think_ydl1_cpu.py \
		packages/fast-qwen3/tests/test_fast_qwen3_gdn_exact_cpu.py \
		packages/fast-qwen3/tests/test_fast_qwen3_rolling_cpu.py \
		packages/fast-qwen3/tests/test_fast_qwen3_multimodal_rolling_cpu.py \
		packages/fast-qwen3/tests/test_lm_head_precision_guard_cpu.py \
		packages/fast-qwen3/tests/test_ms123_guards_cpu.py \
		packages/fast-qwen3/tests/test_self_consistency_cpu.py \
		packages/fast-qwen3/tests/test_fast_qwen3_l5_direct_load_cpu.py \
		packages/fast-qwen3/tests/test_wave4_kernels_and_think_reserve_cpu.py \
		packages/fast-qwen3/tests/test_fs_4b1t_qwen3_neg_inf_masks_cpu.py \
		packages/fast-qwen3/tests/test_prefix_disk_qwen3_cli_cpu.py \
		packages/fast-qwen3/tests/test_prefix_disk_wiring_cpu.py \
		packages/fast-qwen3/tests/test_serve_rolling_sse_qwen3_cli_cpu.py \
		packages/fast-qwen3/tests/test_session_suffix_b1_qwen3_cpu.py \
		packages/fast-qwen3/tests/test_fast_qwen3_rk3_stateless_cpu.py \
		packages/fast-qwen3/tests/test_fs_3u0l_long_context_prefill_cpu.py \
		packages/fast-qwen3/tests/test_qwen3_gdn_wy_dispatch_cpu.py \
		packages/fast-qwen3/tests/test_qwen3_suffix_mtp_cascade_cpu.py \
		packages/fast-qwen3/tests/test_qwen3_worktree_paths_cpu.py \
		packages/fast-qwen3/tests/test_fast_qwen3_rolling_lcp_and_moe_cpu.py \
		packages/fast-qwen3/tests/test_p75t_qwen3_rolling_handoff_cpu.py \
		packages/fast-qwen4/tests/test_cold_candidate_fallback_cpu.py \
		packages/fast-qwen4/tests/test_e8_direct_load_cpu.py \
		packages/fast-qwen4/tests/test_fast_qwen4_tokenizer_cpu.py \
		packages/fast-qwen4/tests/test_fast_qwen4_layers_cpu.py \
		packages/fast-qwen4/tests/test_ple_fast_cpu.py \
		packages/fast-qwen4/tests/test_fast_qwen4_model_engine_cpu.py \
		packages/fast-qwen4/tests/test_fast_qwen4_rolling_cpu.py \
		packages/fast-qwen4/tests/test_fast_qwen4_mtp_cpu.py \
		packages/fast-qwen4/tests/test_fast_qwen4_cli_cpu.py \
		packages/fast-qwen4/tests/test_fast_qwen4_pipeline_cpu.py \
		packages/fast-qwen4/tests/test_fast_qwen4_server_cpu.py \
		packages/fast-qwen4/tests/test_fast_qwen4_rung2_harness_cpu.py \
		packages/fast-qwen4/tests/test_fast_qwen4_expert_offload_cpu.py \
		packages/fast-qwen4/tests/test_fast_qwen4_steals_cpu.py \
		packages/fast-qwen4/tests/test_mixed_prefill_dtype_hoist_cpu.py \
		packages/fast-qwen4/tests/test_vision_escalation_router_cpu.py \
		packages/fast-qwen4/tests/test_vision_vlm_cpu.py \
		packages/fast-qwen4/tests/test_fast_qwen4_l5_direct_load_cpu.py \
		packages/fast-qwen4/tests/test_b_gt_8_qsa_router_floor_cpu.py \
		packages/fast-qwen4/tests/test_qsa_indexer_auto_cpu.py \
		packages/fast-qwen4/tests/test_qsa_indexer_4v6l_cpu.py \
		packages/fast-qwen4/tests/test_wave4_mtp_loop_breaker_cpu.py \
		packages/fast-qwen4/tests/test_wave4_switch_glu_mixed_cpu.py \
		packages/fast-qwen4/tests/test_wave5_qwen4_packager_cpu.py \
		packages/fast-qwen4/tests/test_fs_4b1t_shared_expert_gate_fp32_cpu.py \
		packages/fast-qwen4/tests/test_prefix_disk_qwen4_engine_cli_cpu.py \
		packages/fast-qwen4/tests/test_prefix_disk_rolling_cpu.py \
		packages/fast-qwen4/tests/test_serve_rolling_sse_qwen4_cli_cpu.py \
		packages/fast-qwen4/tests/test_fs_xjs9_multichunk_prefix_cpu.py \
		packages/fast-qwen4/tests/test_mtp_ple_cache_overlap_cpu.py \
		packages/fast-qwen4/tests/test_qsa_indexer_metal_cpu.py \
		packages/fast-qwen4/tests/test_qsa_mma_cutoff_cpu.py \
		packages/fast-qwen4/tests/test_qwen4_packager_uma_lock_guard_cpu.py \
		packages/fast-qwen4/tests/test_qwen4_suffix_mtp_cascade_cpu.py \
		packages/fast-qwen4/tests/test_rc5q_b6_optin_cpu.py \
		packages/fast-qwen4/tests/test_rht128_prefix_tree_cpu.py \
		packages/fast-qwen4/tests/test_fs_3rwg_q4_b1_const_device_cpu.py \
		packages/fast-qwen4/tests/test_fs_2bq2_qsa_indexer_mrope_cpu.py \
		packages/fast-ocr/tests/test_fast_ocr_cpu.py \
		packages/fast-ocr/tests/test_document_fidelity_cpu.py \
		packages/fast-ocr/tests/test_fast_ocr_adaptive_res_cpu.py \
		packages/fast-ocr/tests/test_fast_ocr_deskew_alignment_cpu.py \
		packages/fast-ocr/tests/test_fast_ocr_docling_steals_cpu.py \
		packages/fast-ocr/tests/test_fast_ocr_escalation_router_cpu.py \
		packages/fast-ocr/tests/test_fast_ocr_row_alignment_drift_cpu.py \
		packages/fast-ocr/tests/test_fast_ocr_forms_cpu.py \
		packages/fast-ocr/tests/test_fast_ocr_headers_packets_cpu.py \
		packages/fast-ocr/tests/test_fast_ocr_native_bypass_cpu.py \
		packages/fast-ocr/tests/test_fast_ocr_2col_underscore_bypass_cpu.py \
		packages/fast-ocr/tests/test_native_hf_pre_reflow_cpu.py \
		packages/fast-ocr/tests/test_fast_ocr_ovisocr3_default_cpu.py \
		packages/fast-ocr/tests/test_fast_ocr_reading_order_cpu.py \
		packages/fast-ocr/tests/test_fast_ocr_script_head_cpu.py \
		packages/fast-ocr/tests/test_fast_ocr_table_furniture_steals_cpu.py \
		packages/fast-ocr/tests/test_fast_ocr_vision_completeness_cpu.py \
		packages/fast-ocr/tests/test_fast_ocr_zoom_recover_cpu.py \
		packages/fast-ocr/tests/test_fast_ocr_conf_zoom_trunc_cpu.py \
		packages/fast-ocr/tests/test_fast_ocr_regions_cpu.py \
		packages/fast-ocr/tests/test_fast_ocr_whitepatch_vocab_cpu.py \
		packages/fast-ocr/tests/test_fast_ocr_confidence_splice_cpu.py \
		packages/fast-ocr/tests/test_fast_ocr_gpu_argmax_rolling_cpu.py \
		packages/fast-ocr/tests/test_fast_ocr_rolling_conf_cpu.py \
		packages/fast-ocr/tests/test_fast_ocr_rolling_loop_cpu.py \
		packages/fast-ocr/tests/test_fast_ocr_vision_ipc_cpu.py \
		packages/fast-ocr/tests/test_fast_ocr_batch_parity_cpu.py \
		packages/fast-ocr/tests/test_ocr_accuracy_cpu.py \
		packages/fast-ocr/tests/test_ocr_3d_split_crc_cpu.py \
		packages/fast-ocr/tests/test_conformal_escalation_cpu.py \
		packages/fast-ocr/tests/test_babp_ovis_text_numeric_recovery_cpu.py \
		packages/fast-ocr/tests/test_logprob_confidence_cpu.py \
		packages/fast-ocr/tests/test_ovis_candidate_fallback_cpu.py \
		packages/fast-ocr/tests/test_s1_ocr_guard_cpu.py \
		packages/fast-ocr/tests/test_ovis_gaad_zero_clone_cpu.py \
		packages/fast-ocr/tests/test_ovis_session_suffix_cpu.py \
		packages/fast-ocr/tests/test_ocr_worktree_paths_cpu.py \
		packages/fast-ocr/tests/test_apple_vision_escalation_cpu.py \
		packages/fast-gemma4/tests/test_kie_cpu.py \
		packages/fast-gemma4/tests/test_per_doc_grammar.py \
		packages/fast-gemma4/tests/test_packager_cpu.py \
		packages/fast-gemma4/tests/test_ple_mmap_gating_cpu.py \
		packages/fast-gemma4/tests/test_quant_precision_guards_cpu.py \
		packages/fast-gemma4/tests/test_sampling_topk_cpu.py \
		packages/fast-gemma4/tests/test_speculative_candidate_fallback_cpu.py \
		packages/fast-gemma4/tests/test_step3_adapters_and_block_isolated_cpu.py \
		packages/fast-gemma4/tests/test_tier1_cpu.py \
		packages/fast-gemma4/tests/test_block_isolated_cpu.py \
		packages/fast-gemma4/tests/test_playbook_compiler_cpu.py \
		packages/fast-gemma4/tests/test_mpp_int8_cpu.py \
		packages/fast-gemma4/tests/test_mtp_drafter_cpu.py \
		packages/fast-gemma4/tests/test_cli_mtp_default_cpu.py \
		packages/fast-gemma4/tests/test_fast_gemma4_vision_cpu.py \
		packages/fast-gemma4/tests/test_whitespace_guard_cpu.py \
		packages/fast-gemma4/tests/test_remediation_regressions.py \
		packages/fast-gemma4/tests/test_v23_track_c_regressions.py \
		packages/fast-gemma4/tests/test_keqv_v_only_cpu.py \
		packages/fast-gemma4/tests/test_prefix_reuse_keqv_cpu.py \
		packages/fast-gemma4/tests/test_b_gt_8_loop_decode_fn_cpu.py \
		packages/fast-gemma4/tests/test_b1_single_prefill_cpu.py \
		packages/fast-gemma4/tests/test_prefix_disk_gemma4_cli_cpu.py \
		packages/fast-gemma4/tests/test_prefix_disk_gemma4_cpu.py \
		packages/fast-gemma4/tests/test_serve_rolling_sse_cli_cpu.py \
		packages/fast-gemma4/tests/test_session_suffix_b1_cpu.py \
		packages/fast-gemma4/tests/test_suffix_mtp_cascade_cpu.py \
		packages/fast-gemma4/tests/test_apple10_force_fused_sdpa_cpu.py \
		packages/fast-gemma4/tests/test_wave4_mtp_and_think_reserve_cpu.py \
		packages/fast-gemma4/tests/test_wave4_tiered_ple_cpu.py \
		packages/fast-gemma4/tests/test_wave5_split_ple_and_moe_cpu.py \
		packages/fast-gemma4/tests/test_wave7_gemma4_cand_and_d512_sketch_cpu.py \
		packages/fast-gemma4/tests/test_fs_4b1t_lora_accel_neg_inf_cpu.py \
		packages/fast-gemma4/tests/test_fused_early14_and_b1_reuse_cpu.py \
		packages/fast-gemma4/tests/test_gemma4_packager_uma_lock_guard_cpu.py \
		packages/fast-gemma4/tests/test_keqv_v_only_hydragen_cpu.py \
		packages/fast-gemma4/tests/test_multimodal_surfaces_cpu.py \
		packages/fast-gemma4/tests/test_playbook_compiler_hist11_cpu.py \
		packages/fast-gemma4/tests/test_fs_3rwg_const_device_splitv_cpu.py \
		packages/fast-gemma4/tests/test_p75t_gemma4_rolling_handoff_cpu.py \
		tests/test_bench_cat6_and_setup_cpu.py \
		tests/test_setup_all_cpu.py \
		tests/test_supervised_cpu.py \
		tests/test_arrivals_cpu.py \
		tests/test_bench_observations_cpu.py \
		tests/test_qwen4_actions_cpu.py tests/test_qwen4_startup_cpu.py \
		tests/test_qwen4_layout_cpu.py tests/test_qwen4_admission_cpu.py tests/test_qwen4_loader_inputs_cpu.py tests/test_qwen4_watch_cpu.py \
		tests/test_step6_ocr_escalation_packagers_setup_cpu.py \
		tests/test_step7_coreml_ane_rank_mtp_wiring_cpu.py \
		tests/test_fs_xzgh_b32_prefix_cal_ocr_cpu.py \
		tests/test_benchmark_suites_cpu.py \
		tests/test_gemma_workload_observations_cpu.py \
		tests/test_workload_comparison_cpu.py \
		tests/test_workload_grounding_cpu.py \
		tests/test_workload_scenarios_cpu.py \
		tests/test_workload_routes_cpu.py \
		tests/test_workload_outcomes_cpu.py \
		tests/test_workload_qualification_cpu.py \
		tests/test_benchmark_hardest_cpu.py \
		tests/test_bench_lib_w10_cpu.py \
		tests/test_dev_loop_cpu.py \
		tests/test_bench_ocr9_tier2_cpu.py \
		tests/test_leak_check_cpu.py \
		tests/test_lean_registry_cpu.py \
		-k "not mpp_matmul and not _gpu"; \
	rc1b=$$?; \
	echo "==> [test-cpu 2/7] prefix_tree CPU"; \
	$(PYTHON) -m pytest -v packages/fast-shared/tests/test_prefix_tree_cpu.py && \
	$(PYTHON) -m pytest -v packages/fast-gemma4/tests/test_prefix_tree_cpu.py; \
	rc2=$$?; \
	echo "==> [test-cpu 3/7] bge / embeddinggemma-2 / gemma4 CPU subsets"; \
	$(PYTHON) -m pytest -v \
		packages/fast-bge-small/tests/test_fast_bge_small.py \
		packages/fast-bge-small/tests/test_bge_cpu_batch_amx_cpu.py \
		packages/fast-bge-small/tests/test_bge_ane_fallback_and_stats_cpu.py \
		packages/fast-embeddinggemma-2/tests/test_fast_embeddinggemma_2.py \
		packages/fast-gemma4/tests/test_fast_gemma4.py \
		packages/fast-gemma4/tests/test_ane_hybrid_and_writer.py \
		-k "(test_slice_ocr_pages_utf8 or _cpu) and not test_vectorized_cpu_query_dylib_parity"; \
	rc3=$$?; \
	echo "==> [test-cpu 4/7] fast-pplx CPU"; \
	$(PYTHON) -m pytest -v packages/fast-pplx/tests -m "not gpu_ane"; \
	rc4=$$?; \
	echo "==> [test-cpu 5/7] REAPO, Showcase & CPU Hybrid import isolation (no MLX)"; \
	$(PYTHON) -m pytest -v $(SHARED_NO_MLX_TESTS) tests/test_showcase_cpu.py tests/test_showcase_ane_fallback_guard_cpu.py tests/test_vpack_peers_bench_cpu.py tests/test_vpack_scenarios_cpu.py; \
	rc5=$$?; \
	echo "==> [test-cpu 6/7] fast-worker & fast-agent pure-stdlib CPU & import isolation"; \
	$(PYTHON) -m pytest -v \
		packages/fast-worker/tests/test_store_and_scheduler_cpu.py \
		packages/fast-worker/tests/test_telemetry_and_quiescence_cpu.py \
		packages/fast-worker/tests/test_placement_and_executor_cpu.py \
		packages/fast-worker/tests/test_coordinator_cpu.py \
		packages/fast-worker/tests/test_agent_runtime_cpu.py \
		packages/fast-worker/tests/test_resident_cpu.py \
		packages/fast-worker/tests/test_protected_cpu.py \
		packages/fast-worker/tests/test_cli_and_sync_cpu.py \
		packages/fast-worker/tests/test_darwin_native_primitives_cpu.py \
		packages/fast-worker/tests/test_gpu_pause_and_executor_native_cpu.py \
		packages/fast-worker/tests/test_wave2b_pause_bonjour_pressure_cpu.py \
		packages/fast-agent/tests; \
	rc6=$$?; \
	echo "=== test-cpu group summary ==="; \
	echo "  group 1a (shared/decision/emb2/gpt-oss CPU): exit $$rc1a"; \
	echo "  group 1b (qwen3/qwen4/ocr/gemma4/repo CPU): exit $$rc1b"; \
	echo "  group 2 (prefix_tree CPU): exit $$rc2"; \
	echo "  group 3 (bge/emb2/gemma4 _cpu): exit $$rc3"; \
	echo "  group 4 (fast-pplx CPU): exit $$rc4"; \
	echo "  group 5 (REAPO & Showcase no-MLX isolation): exit $$rc5"; \
	echo "  group 6 (fast-worker CPU + import isolation): exit $$rc6"; \
	if [ $$rc1a -ne 0 ] || [ $$rc1b -ne 0 ] || [ $$rc2 -ne 0 ] || [ $$rc3 -ne 0 ] || [ $$rc4 -ne 0 ] || [ $$rc5 -ne 0 ] || [ $$rc6 -ne 0 ]; then \
		exit 1; \
	fi

test-cpu-pausable:
	$(PYTHON) -m fast_worker.cli run --profile cpu --pausable --est-sec 900 --timeout-sec 2400 --label "test-cpu" -- $(MAKE) test-cpu

# This client submits its own GPU jobs. Keep it outside the test-hw reservation.
test-gateway-worker:
	FAST_GATEWAY_WORKER_LIVE=1 $(PYTHON) -m pytest -vs $(GATEWAY_WORKER_TEST)

test-hw: hw-check
	$(PYTHON) -m pytest -v $(SHARED_NO_MLX_TESTS)
	$(PYTHON) -m pytest -v packages/fast-shared/tests $(addprefix --ignore=,$(SHARED_NO_MLX_TESTS) $(GATEWAY_WORKER_TEST))
	@for pkg in fast-search fast-bge-small fast-embeddinggemma-2 fast-gpt-oss fast-gemma4 fast-decision-models fast-pplx fast-qwen3 fast-qwen4 fast-ocr fast-worker fast-agent; do \
		echo "==> Running full pytest suite for packages/$$pkg"; \
		$(PYTHON) -m pytest -v packages/$$pkg/tests || exit 1; \
	done
	$(PYTHON) -m pytest -v tests/test_setup_all_cpu.py tests/test_benchmark_suites_cpu.py tests/test_benchmark_hardest_cpu.py

bench-hardest:
	$(PYTHON) scripts/benchmark_hardest.py --profile standard

bench-hardest-vs-stock:
	$(PYTHON) scripts/benchmark_hardest.py --profile standard --stock-mlx-baseline

bench-text-2m:
	$(PYTHON) scripts/benchmark_hardest.py --profile text-2m

bench-text-2m-vs-stock:
	$(PYTHON) scripts/benchmark_hardest.py --profile text-2m --stock-mlx-baseline

bench-medium-2m:
	$(PYTHON) scripts/benchmark_hardest.py --profile medium-2m

bench-medium-2m-vs-stock:
	$(PYTHON) scripts/benchmark_hardest.py --profile medium-2m --stock-mlx-baseline

bench-long-context:
	$(PYTHON) scripts/benchmark_hardest.py --profile long-context

bench-long-context-fast:
	$(PYTHON) scripts/benchmark_hardest.py --profile long-context-fast

bench-ocr-hard-fast:
	$(PYTHON) scripts/benchmark_hardest.py --profile ocr-hard-fast

bench-ocr-hard:
	$(PYTHON) scripts/benchmark_hardest.py --profile ocr-hard-full

bench-gov-ocr:
	$(PYTHON) scripts/benchmark_hardest.py --profile gov-ocr

bench-gov-ocr-fast:
	$(PYTHON) scripts/benchmark_hardest.py --profile gov-ocr-fast

bench-qwen4-hard:
	$(PYTHON) scripts/benchmark_hardest.py --profile qwen4-hard

bench-qwen4-fast:
	$(PYTHON) scripts/benchmark_hardest.py --profile qwen4-fast

PKG ?= fast-qwen3
DEV_ARGS ?=
SHOWCASE_ARGS ?=

bench-dev:
	$(PYTHON) scripts/benchmark_hardest.py --dev-loop --packages $(PKG) $(DEV_ARGS)

bench-showcase:
	$(PYTHON) scripts/benchmark_hardest.py --showcase $(SHOWCASE_ARGS)

sync:
	$(PYTHON) scripts/sync_from_siblings.py

sync-check:
	$(PYTHON) scripts/sync_from_siblings.py --check

sync-clean-check:
	$(PYTHON) scripts/sync_from_siblings.py --check --require-clean

# Leak scan with git grep over tracked files (plus untracked, unignored ones), so it works in any clone or worktree and
# fails on any hit or git error. The patterns live here, outside the scanned paths. `LEAK_REV=<commit>` scans a commit.
LEAK_PATTERN := /users/|\.gemini|antigravity|\.cache/archive-release|focus-macbook|~/work|~/desktop|~/documents|~/downloads|congress|docmeta|hhrg|crpt|senate|committee|appropriations|fused_v4|rosters_lookup
LEAK_PATHS := packages scripts tests docs pyproject.toml .agents LICENSE .gitignore README.md CHANGELOG.md
LEAK_HOME_PATTERN := ~/
LEAK_HOME_PATHS := docs README.md CHANGELOG.md pyproject.toml .agents LICENSE .gitignore
LEAK_REV ?=

leak-check:
	@$(PYTHON) scripts/leak_check.py $(if $(LEAK_REV),--rev $(LEAK_REV)) \
		--check '$(LEAK_PATTERN)' $(LEAK_PATHS) \
		--check '$(LEAK_HOME_PATTERN)' $(LEAK_HOME_PATHS)
