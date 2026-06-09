#!/usr/bin/env nextflow
nextflow.enable.dsl=2


workflow SUPERVISED {
    take:
        splits_file // Channel<Path>

    main:
        def condition_label = 'baseline'
        def run_test_enabled = params.run_test == null ? true : params.run_test.toString().toBoolean()
        models_ch = Channel.from(params.model_names)
            .filter { model_name ->
                def model_lc = model_name.toLowerCase()
                !model_lc.contains("colbert") && !model_lc.contains("flan-t5") && !model_lc.contains("/t5")
            }
        base_input_ch = models_ch.combine(Channel.fromPath(params.data)).combine(splits_file)
            .map { model_name, data, splits -> tuple(model_name, data, splits) }
        model_data_ch = MERGE_SPLITS_SUPERVISED(base_input_ch)
        def fixed_hparams_enabled = params.finetune_fixed_hparams == null ? false : params.finetune_fixed_hparams.toString().toBoolean()
        def fixed_lr = params.finetune_fixed_learning_rate ?: 5e-5
        def fixed_wd = params.finetune_fixed_weight_decay != null ? params.finetune_fixed_weight_decay : 0.0
        def var_seeds_ch = Channel.from(params.var_seeds)
        test_ch = Channel.empty()

        if (fixed_hparams_enabled) {
            test_ch = model_data_ch
                .combine(var_seeds_ch)
                .map { model_name, datapath, var_seed ->
                    tuple(datapath, model_name, fixed_lr, fixed_wd, var_seed, condition_label)
                }
        } else {
            hp_for_sweep = Channel.from(params.learning_rates)
                .combine(Channel.from(params.weight_decays))

            train_sweep_input = model_data_ch
                .combine(hp_for_sweep)
                .map { model_name, datapath, lr, wd ->
                    tuple(condition_label, model_name, lr, wd, datapath)
                }

            sweep_results_ch = TRAIN_SWEEP(
                train_sweep_input,
                params.max_batch,
                params.max_epoch,
                params.train_seed
            )

            grouped_sweep_ch = sweep_results_ch
                .groupTuple(by: 0)
                .map { model_name, lrs, wds, files ->
                    def runs = (0..<lrs.size()).collect { i ->
                        [model_name, lrs[i], wds[i], files[i]]
                    }
                    runs.sort { a, b ->
                        def cmp = a[1] <=> b[1]
                        if (cmp == 0) {
                            cmp = a[2] <=> b[2]
                        }
                        return cmp
                    }
                    return tuple(condition_label, model_name, runs)
                }

            best_hp_file_ch = SELECT_HP(
                grouped_sweep_ch,
                params.metric_for_hp,
                params.greater_is_better
            )

            best_hps_ch = PARSE_HP(best_hp_file_ch)
            best_hps_ch_parsed = best_hps_ch
                .splitCsv(header:true)
                .map { row -> tuple(row.model_name, row.learning_rate, row.weight_decay) }

            test_ch = best_hps_ch_parsed
                .join(model_data_ch, by: 0)
                .combine(var_seeds_ch)
                .map { model_name, best_lr, best_wd, datapath, var_seed ->
                    tuple(datapath, model_name, best_lr, best_wd, var_seed, condition_label)
                }
        }

        TEST_BEST(
            test_ch,
            params.max_batch,
            params.max_epoch,
            params.train_seed,
            run_test_enabled
        )

        grouped_test_results = TEST_BEST.out.groupTuple(by: [0,1,2,3])
            .map { condition, model_name, lr, wd, seeds, result_dirs ->
                tuple(condition, model_name, lr, wd, params.var_seeds, result_dirs)
            }

        aggregated_results = AGGREGATE_TEST_RESULTS(grouped_test_results)

        if (params.run_stats) {
            // Stage 4: Statistical comparison across model variants (cache-safe; reads aggregated outputs only)
            // Build a per-condition list of aggregated_metrics.json files with stable labels.
            stats_input_ch = aggregated_results
                .map { condition, model_name, lr, wd, agg_json ->
                    def safeModel = model_name.replaceAll('/', '-')
                    def label = "${safeModel}_lr_${lr}_wd_${wd}"
                    tuple(condition, label, agg_json)
                }
                .groupTuple(by: 0)
                .map { condition, labels, files ->
                    tuple(condition, labels, files)
                }
                .filter { condition, labels, files -> labels.size() >= 2 }

            COMPARE_MODEL_VARIANTS_STATS(stats_input_ch)
            PLOT_MODEL_VARIANTS_FIGURES(stats_input_ch)
        }

    emit:
        aggregated_results = aggregated_results
}

process MERGE_SPLITS_SUPERVISED {
    label 'Orion'
    publishDir { "${params.results_finetune ?: params.results}/supervised_inputs/${model_name.replaceAll('/', '-')}" }, mode: 'copy'

    input:
    tuple val(model_name), path(data), path(splits)

    output:
    tuple val(model_name), path("split_data.csv")

    script:
    """
    python ${params.scripts}/utils/merge_data_splits.py \\
        --data ${data} \\
        --splits ${splits} \\
        --id_col ${params.id_col} \\
        --split_col split \\
        --output_csv split_data.csv \\
        --manifest split_manifest.json
    """
}

process TRAIN_SWEEP {
    label 'GPU'
    publishDir { "${params.results_finetune ?: params.results}/00-sweep/${condition}/${model_name.replaceAll('/', '-')}/lr_${learning_rate}_wd_${weight_decay}" }, mode: 'copy'

    input:
    tuple val(condition), val(model_name), val(learning_rate), val(weight_decay), path(datapath)
    val(max_batch)
    val(epochs)
    val(train_seed)

    output:
    tuple val(model_name), val(learning_rate), val(weight_decay), path("metrics.txt")

    script:
    def model_lc = model_name.toLowerCase()
    def base_len = params.default_max_length ?: 512
    def long_len = params.longformer_max_length ?: 4096
    def max_len = model_lc.contains("longformer") ? long_len : base_len
    def fp16_enabled = params.use_fp16 == null ? true : params.use_fp16
    def bf16_enabled = params.use_bf16 == null ? false : params.use_bf16
    def fp16_excludes = (params.fp16_exclude_models ?: []) + ["flan-t5", "t5"]
    def disable_fp16 = fp16_excludes.any { model_lc.contains(it.toString().toLowerCase()) }
    def fp16_flag = (fp16_enabled && !disable_fp16) ? "--fp16" : ""
    def bf16_flag = (bf16_enabled && !disable_fp16) ? "--bf16" : ""
    def subset_frac = params.hp_train_subset_frac ?: 1.0
    def subset_stratified = params.hp_train_subset_stratified ? "--train_subset_stratified" : ""
    def evalSubsetFrac = params.hp_eval_subset_frac ?: 1.0
    def evalSubsetStratified = params.hp_eval_subset_stratified ? "--eval_subset_stratified" : ""
    def grad_accum = params.gradient_accumulation_steps ?: 1
    def autoBatchFlag = (params.auto_batch_size == null || params.auto_batch_size.toString().toBoolean()) ? "--auto_batch_size" : ""
    def autoBatchMax = params.auto_batch_size_max ?: params.max_batch ?: 32
    def autoBatchSafety = params.auto_batch_size_safety_factor ?: 0.8
    def numWorkers = params.num_workers != null ? params.num_workers : 4
    def hpEvalSteps = params.hp_eval_steps ?: 50
    def saveTotalLimit = params.save_total_limit ?: 2
    def cacheTokenizationFlag = (params.cache_tokenization == null || params.cache_tokenization.toString().toBoolean()) ? "--cache_tokenization" : "--no_cache_tokenization"
    def lr_scheduler_type = params.lr_scheduler_type ?: "linear"
    def warmup_steps = params.warmup_steps ?: 0
    def earlyStoppingPatience = params.early_stopping_patience ?: 3
    def torchCompileFlag = params.torch_compile ? "--torch_compile" : ""
    def torchCompileBackendFlag = params.torch_compile ? "--torch_compile_backend ${params.torch_compile_backend ?: 'inductor'}" : ""
    def torchCompileModeFlag = params.torch_compile ? "--torch_compile_mode ${params.torch_compile_mode ?: 'reduce-overhead'}" : ""
    def cudagraphSkipDynamicGraphsFlag = params.cudagraph_skip_dynamic_graphs ? "--cudagraph_skip_dynamic_graphs" : ""
    def cudagraphWarnLimitFlag = params.cudagraph_dynamic_shape_warn_limit != null ? "--cudagraph_dynamic_shape_warn_limit ${params.cudagraph_dynamic_shape_warn_limit}" : ""
    def allowTf32Flag = params.allow_tf32 ? "--allow_tf32" : ""
    def matmulPrecision = params.matmul_precision ?: "highest"
    def deterministicFlag = (params.deterministic_algorithms == null || params.deterministic_algorithms.toString().toBoolean()) ? "--deterministic_algorithms" : "--no_deterministic_algorithms"
    def attnExcludes = params.attn_implementation_exclude_models ?: ["xlnet"]
    def disableAttnImplementation = attnExcludes.any { model_lc.contains(it.toString().toLowerCase()) }
    def attnImplementationFlag = (params.attn_implementation && !disableAttnImplementation) ? "--attn_implementation ${params.attn_implementation}" : ""
    def loss_type = params.loss_type ?: "baseline_bce"
    def model_architecture = params.model_architecture ?: "linear"
    def label_description_flag = params.label_description_path ? "--label_description_path ${params.label_description_path}" : ""
    def chain_order_mode = params.chain_order_mode ?: "dataset"
    def chain_ensemble_size = params.chain_ensemble_size ?: 3
    def graph_edge_mode = params.graph_edge_mode ?: "cooccurrence"
    def graph_num_layers = params.graph_num_layers ?: 2
    def graph_dropout = params.graph_dropout ?: 0.1
    def classifier_dropout = params.classifier_dropout ?: 0.1
    def use_peft_flag = params.use_peft ? "--use_peft" : ""
    def peft_rank = params.peft_rank ?: 8
    def peft_alpha = params.peft_alpha ?: 16
    def peft_dropout = params.peft_dropout ?: 0.05
    def peft_targets = params.peft_target_modules instanceof Collection ? params.peft_target_modules.collect { it.toString() } : []
    def peft_target_modules_flag = peft_targets ? "--peft_target_modules ${peft_targets.join(' ')}" : ""
    def dynamic_padding_flag = params.dynamic_padding ? "--dynamic_padding" : ""
    def group_by_length_flag = params.group_by_length ? "--group_by_length" : ""
    def crf_lambda = params.crf_lambda ?: 0.0
    def crf_edge_mode = params.crf_edge_mode ?: "cooccurrence"
    """
    python ${params.scripts}/core/train.py \
        --data_path ${datapath} \
        --model_name "${model_name}" \
        --max_length ${max_len} \
        --learning_rate ${learning_rate} \
        --weight_decay ${weight_decay} \
        --loss_type ${loss_type} \
        --model_architecture ${model_architecture} \
        ${label_description_flag} \
        --chain_order_mode ${chain_order_mode} \
        --chain_ensemble_size ${chain_ensemble_size} \
        --graph_edge_mode ${graph_edge_mode} \
        --graph_num_layers ${graph_num_layers} \
        --graph_dropout ${graph_dropout} \
        --classifier_dropout ${classifier_dropout} \
        ${use_peft_flag} \
        --peft_rank ${peft_rank} \
        --peft_alpha ${peft_alpha} \
        --peft_dropout ${peft_dropout} \
        ${peft_target_modules_flag} \
        ${dynamic_padding_flag} \
        ${group_by_length_flag} \
        --crf_lambda ${crf_lambda} \
        --crf_edge_mode ${crf_edge_mode} \
        --batch_size ${max_batch} \
        ${autoBatchFlag} \
        --auto_batch_size_max ${autoBatchMax} \
        --auto_batch_size_safety_factor ${autoBatchSafety} \
        --epochs ${epochs} \
        --num_workers ${numWorkers} \
        --lr_scheduler_type ${lr_scheduler_type} \
        --warmup_steps ${warmup_steps} \
        --logging_steps 50 \
        --eval_steps ${hpEvalSteps} \
        --save_total_limit ${saveTotalLimit} \
        --early_stopping_patience ${earlyStoppingPatience} \
        --train_seed ${train_seed} \
        --var_seed ${train_seed} \
        --output_dir . \
        --logging_dir runs \
        ${torchCompileFlag} \
        ${torchCompileBackendFlag} \
        ${torchCompileModeFlag} \
        ${cudagraphSkipDynamicGraphsFlag} \
        ${cudagraphWarnLimitFlag} \
        ${allowTf32Flag} \
        --matmul_precision ${matmulPrecision} \
        ${deterministicFlag} \
        ${attnImplementationFlag} \
        --train_subset_frac ${subset_frac} \
        ${subset_stratified} \
        --eval_subset_frac ${evalSubsetFrac} \
        ${evalSubsetStratified} \
        ${cacheTokenizationFlag} \
        ${fp16_flag} \
        ${bf16_flag} \
        --gradient_accumulation_steps ${grad_accum} \
        --no_plot_pr
    """
}

process SELECT_HP {
    label 'Orion'
    publishDir { "${params.results_finetune ?: params.results}/01-sweep_summary/${condition}/${model_name.replaceAll('/', '-')}" }, mode: 'copy'

    input:
    tuple val(condition), val(model_name), val(input_tuples) // This will be a List of tuples
    val(metric_for_hp)
    val(greater_is_better)

    output:
    path("best_hparams.tsv")

    script:
    def greater_is_better_flag = greater_is_better ? "--greater_is_better" : ""
    """
    python ${params.scripts}/utils/select_best_hparams.py \
        ${input_tuples} \
        --metric_for_hp ${metric_for_hp} \
        ${greater_is_better_flag}
    """
}

process PARSE_HP {
    label 'Orion'

    input:
    path(best_hparams_file)

    output:
    path 'best_hps.csv'

    script:
    """
    cat ${best_hparams_file} | tr '\t' ',' > best_hps.csv
    """
}

process TEST_BEST {
    label 'GPU'
    publishDir { "${params.results_finetune ?: params.results}/02-test/${condition}/${model_name.replaceAll('/', '-')}/lr_${best_lr}_wd_${best_wd}_trainseed_${train_seed}_varseed_${var_seed}" }, mode: 'copy'

    input:
    tuple path(datapath), val(model_name), val(best_lr), val(best_wd), val(var_seed), val(condition)
    val(max_batch)
    val(epochs)
    val(train_seed)
    val(run_test)

    output:
    tuple val(condition), val(model_name), val(best_lr), val(best_wd), val(var_seed), path("final_model")

    script:
    def calibrateFlag = params.calibrate ? "--calibrate" : ""
    def plotFlag = params.plot_pr ? "--plot_pr" : "--no_plot_pr"
    def model_lc = model_name.toLowerCase()
    def base_len = params.default_max_length ?: 512
    def long_len = params.longformer_max_length ?: 4096
    def max_len = model_lc.contains("longformer") ? long_len : base_len
    def fp16_enabled = params.use_fp16 == null ? true : params.use_fp16
    def bf16_enabled = params.use_bf16 == null ? false : params.use_bf16
    def fp16_excludes = (params.fp16_exclude_models ?: []) + ["flan-t5", "t5"]
    def disable_fp16 = fp16_excludes.any { model_lc.contains(it.toString().toLowerCase()) }
    def fp16_flag = (fp16_enabled && !disable_fp16) ? "--fp16" : ""
    def bf16_flag = (bf16_enabled && !disable_fp16) ? "--bf16" : ""
    def grad_accum = params.gradient_accumulation_steps ?: 1
    def autoBatchFlag = (params.auto_batch_size == null || params.auto_batch_size.toString().toBoolean()) ? "--auto_batch_size" : ""
    def autoBatchMax = params.auto_batch_size_max ?: params.max_batch ?: 32
    def autoBatchSafety = params.auto_batch_size_safety_factor ?: 0.8
    def numWorkers = params.num_workers != null ? params.num_workers : 4
    def evalSteps = params.eval_steps ?: 250
    def saveTotalLimit = params.save_total_limit ?: 2
    def cacheTokenizationFlag = (params.cache_tokenization == null || params.cache_tokenization.toString().toBoolean()) ? "--cache_tokenization" : "--no_cache_tokenization"
    def lr_scheduler_type = params.lr_scheduler_type ?: "linear"
    def warmup_steps = params.warmup_steps ?: 0
    def earlyStoppingPatience = params.early_stopping_patience ?: 3
    def torchCompileFlag = params.torch_compile ? "--torch_compile" : ""
    def torchCompileBackendFlag = params.torch_compile ? "--torch_compile_backend ${params.torch_compile_backend ?: 'inductor'}" : ""
    def torchCompileModeFlag = params.torch_compile ? "--torch_compile_mode ${params.torch_compile_mode ?: 'reduce-overhead'}" : ""
    def cudagraphSkipDynamicGraphsFlag = params.cudagraph_skip_dynamic_graphs ? "--cudagraph_skip_dynamic_graphs" : ""
    def cudagraphWarnLimitFlag = params.cudagraph_dynamic_shape_warn_limit != null ? "--cudagraph_dynamic_shape_warn_limit ${params.cudagraph_dynamic_shape_warn_limit}" : ""
    def allowTf32Flag = params.allow_tf32 ? "--allow_tf32" : ""
    def matmulPrecision = params.matmul_precision ?: "highest"
    def deterministicFlag = (params.deterministic_algorithms == null || params.deterministic_algorithms.toString().toBoolean()) ? "--deterministic_algorithms" : "--no_deterministic_algorithms"
    def attnExcludes = params.attn_implementation_exclude_models ?: ["xlnet"]
    def disableAttnImplementation = attnExcludes.any { model_lc.contains(it.toString().toLowerCase()) }
    def attnImplementationFlag = (params.attn_implementation && !disableAttnImplementation) ? "--attn_implementation ${params.attn_implementation}" : ""
    def loss_type = params.loss_type ?: "baseline_bce"
    def model_architecture = params.model_architecture ?: "linear"
    def label_description_flag = params.label_description_path ? "--label_description_path ${params.label_description_path}" : ""
    def chain_order_mode = params.chain_order_mode ?: "dataset"
    def chain_ensemble_size = params.chain_ensemble_size ?: 3
    def graph_edge_mode = params.graph_edge_mode ?: "cooccurrence"
    def graph_num_layers = params.graph_num_layers ?: 2
    def graph_dropout = params.graph_dropout ?: 0.1
    def classifier_dropout = params.classifier_dropout ?: 0.1
    def use_peft_flag = params.use_peft ? "--use_peft" : ""
    def peft_rank = params.peft_rank ?: 8
    def peft_alpha = params.peft_alpha ?: 16
    def peft_dropout = params.peft_dropout ?: 0.05
    def peft_targets = params.peft_target_modules instanceof Collection ? params.peft_target_modules.collect { it.toString() } : []
    def peft_target_modules_flag = peft_targets ? "--peft_target_modules ${peft_targets.join(' ')}" : ""
    def dynamic_padding_flag = params.dynamic_padding ? "--dynamic_padding" : ""
    def group_by_length_flag = params.group_by_length ? "--group_by_length" : ""
    def crf_lambda = params.crf_lambda ?: 0.0
    def crf_edge_mode = params.crf_edge_mode ?: "cooccurrence"
    def trainSubsetFrac = params.train_subset_frac ?: 1.0
    def trainSubsetStratified = params.train_subset_stratified ? "--train_subset_stratified" : ""
    def evalSubsetFrac = params.eval_subset_frac ?: 1.0
    def evalSubsetStratified = params.eval_subset_stratified ? "--eval_subset_stratified" : ""
    """
    python ${params.scripts}/core/train.py \
        --data_path ${datapath} \
        --model_name ${model_name} \
        --max_length ${max_len} \
        --learning_rate ${best_lr} \
        --weight_decay ${best_wd} \
        --loss_type ${loss_type} \
        --model_architecture ${model_architecture} \
        ${label_description_flag} \
        --chain_order_mode ${chain_order_mode} \
        --chain_ensemble_size ${chain_ensemble_size} \
        --graph_edge_mode ${graph_edge_mode} \
        --graph_num_layers ${graph_num_layers} \
        --graph_dropout ${graph_dropout} \
        --classifier_dropout ${classifier_dropout} \
        ${use_peft_flag} \
        --peft_rank ${peft_rank} \
        --peft_alpha ${peft_alpha} \
        --peft_dropout ${peft_dropout} \
        ${peft_target_modules_flag} \
        ${dynamic_padding_flag} \
        ${group_by_length_flag} \
        --crf_lambda ${crf_lambda} \
        --crf_edge_mode ${crf_edge_mode} \
        --batch_size ${max_batch} \
        ${autoBatchFlag} \
        --auto_batch_size_max ${autoBatchMax} \
        --auto_batch_size_safety_factor ${autoBatchSafety} \
        --epochs ${epochs} \
        --num_workers ${numWorkers} \
        --lr_scheduler_type ${lr_scheduler_type} \
        --warmup_steps ${warmup_steps} \
        --logging_steps 50 \
        --eval_steps ${evalSteps} \
        --save_total_limit ${saveTotalLimit} \
        --early_stopping_patience ${earlyStoppingPatience} \
        --train_seed ${train_seed} \
        --var_seed ${var_seed} \
        --output_dir final_model \
        --logging_dir runs \
        ${torchCompileFlag} \
        ${torchCompileBackendFlag} \
        ${torchCompileModeFlag} \
        ${cudagraphSkipDynamicGraphsFlag} \
        ${cudagraphWarnLimitFlag} \
        ${allowTf32Flag} \
        --matmul_precision ${matmulPrecision} \
        ${deterministicFlag} \
        ${attnImplementationFlag} \
        --train_subset_frac ${trainSubsetFrac} \
        ${trainSubsetStratified} \
        --eval_subset_frac ${evalSubsetFrac} \
        ${evalSubsetStratified} \
        ${fp16_flag} \
        ${bf16_flag} \
        ${cacheTokenizationFlag} \
        --gradient_accumulation_steps ${grad_accum} \
        ${calibrateFlag} \
        --calibration_method ${params.calibration_method} \
        --calibration_max_iter ${params.calibration_max_iter} \
        --calibration_lr ${params.calibration_lr} \
        --threshold_policy ${params.threshold_policy} \
        --threshold_grid_step ${params.threshold_grid_step} \
        --threshold_min ${params.threshold_min} \
        --threshold_max ${params.threshold_max} \
        --threshold_beta ${params.threshold_beta} \
        ${plotFlag} \
        --plot_dir ${params.plot_dir} \
        ${run_test ? '--run_test' : ''}
    """
}

process AGGREGATE_TEST_RESULTS {
    label 'Orion'
    publishDir { "${params.results_finetune ?: params.results}/03-aggregated_results/${condition}/${model_name.replaceAll('/', '-')}/lr_${lr}_wd_${wd}" }, mode: 'copy'

    input:
    tuple val(condition), val(model_name), val(lr), val(wd), val(seeds), val(result_dirs)

    output:
    tuple val(condition), val(model_name), val(lr), val(wd), path("${model_name.replaceAll('/', '-')}_lr_${lr}_wd_${wd}_aggregated_metrics.json")

    script:
    def out_name = "${model_name.replaceAll('/', '-')}_lr_${lr}_wd_${wd}_aggregated_metrics.json"
    def result_dirs_args = result_dirs.collect { "\"${it.toString()}\"" }.join(' ')
    def seeds_arg = seeds.collect { it.toString() }.join(' ')
    """
    python ${params.scripts}/utils/aggregate_results.py \\
        ${result_dirs_args} \\
        --seeds ${seeds_arg} \\
        --output_file ${out_name}
    """
}

process COMPARE_MODEL_VARIANTS_STATS {
    label 'Orion'
    publishDir { "${params.results}/04-statistical_tests/${condition}" }, mode: 'copy'

    input:
    tuple val(condition), val(labels), path(metric_files)

    output:
    path("friedman_omnibus.tsv")
    path("pairwise_wilcoxon.tsv")
    path("model_summary.tsv")
    path("model_comparison_report.txt")

    script:
    // Build arguments as label=path pairs. labels and metric_files are aligned by construction.
    def pairs = (0..<labels.size()).collect { i -> "'${labels[i]}=${metric_files[i].toString()}'" }
    def pairs_args = pairs.join(' ')

    """
    python ${params.scripts}/utils/model_variant_stats.py \\
        ${pairs_args} \\
        --metrics test_auprc_macro test_auprc_micro test_f1_macro test_f1_micro \\
        --alpha 0.05 \\
        --n_boot 5000 \\
        --out_prefix .
    """
}

process PLOT_MODEL_VARIANTS_FIGURES {
    label 'Orion'
    publishDir { "${params.results}/05-figures/${condition}" }, mode: 'copy'

    input:
    tuple val(condition), val(labels), path(metric_files)

    output:
    path("performance_panel.pdf")
    path("performance_panel.tiff")
    path("performance_panel.eps")
    path("pairwise_heatmaps.pdf")
    path("pairwise_heatmaps.tiff")
    path("pairwise_heatmaps.eps")
    path("rank_stability.pdf")
    path("rank_stability.tiff")
    path("rank_stability.eps")
    path("baseline_deltas.pdf")
    path("baseline_deltas.tiff")
    path("baseline_deltas.eps")
    path("model_summary_for_plots.tsv")

    script:
    // Build arguments as label=path pairs. labels and metric_files are aligned by construction.
    def pairs = (0..<labels.size()).collect { i -> "'${labels[i]}=${metric_files[i].toString()}'" }
    def pairs_args = pairs.join(' ')

    // Optional baseline label for delta plots; if not set, script will choose a reasonable default.
    def baseline_arg = params.plot_baseline_label ? "--baseline_label \"${params.plot_baseline_label}\"" : ""

    """
    python ${params.scripts}/utils/model_variants_plots.py \\
        ${pairs_args} \\
        --metrics test_auprc_micro test_auprc_macro test_f1_micro test_f1_macro \\
        --out_dir . \\
        ${baseline_arg}
    """
}
