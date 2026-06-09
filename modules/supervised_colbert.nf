#!/usr/bin/env nextflow
nextflow.enable.dsl=2

workflow SUPERVISED_COLBERT {
    take:
        splits_ch

    main:
        def condition_label = 'baseline'
        def run_test_enabled = params.run_test == null ? true : params.run_test.toString().toBoolean()
        def run_stats_enabled = params.run_stats == null ? true : params.run_stats.toString().toBoolean()
        def combine_model_comparison_enabled = params.combine_model_comparison == null ? false : params.combine_model_comparison.toString().toBoolean()
        def colbert_models_ch = Channel.from(params.model_names).filter { it.toLowerCase().contains('colbert') }
        def base_input_ch = colbert_models_ch.combine(Channel.fromPath(params.data)).combine(splits_ch)
            .map { model_name, data, splits -> tuple(model_name, data, splits) }

        def model_data_ch = MERGE_SPLITS_COLBERT(base_input_ch)
        def fixed_hparams_enabled = params.finetune_fixed_hparams == null ? false : params.finetune_fixed_hparams.toString().toBoolean()
        def fixed_lr = params.finetune_fixed_learning_rate ?: 5e-5
        def fixed_wd = params.finetune_fixed_weight_decay != null ? params.finetune_fixed_weight_decay : 0.0
        def var_seeds_ch = Channel.from(params.var_seeds)
        test_ch = Channel.empty()

        if (fixed_hparams_enabled) {
            test_ch = model_data_ch
                .combine(var_seeds_ch)
                .map { model_name, data_path, var_seed ->
                    tuple(data_path, model_name, fixed_lr, fixed_wd, var_seed, condition_label)
                }
        } else {
            hp_for_sweep = Channel.from(params.learning_rates).combine(Channel.from(params.weight_decays))
            train_sweep_input = model_data_ch.combine(hp_for_sweep).map { model_name, data_path, lr, wd ->
                tuple(condition_label, model_name, lr, wd, data_path)
            }

            sweep_results_ch = TRAIN_SWEEP_COLBERT(train_sweep_input, params.max_batch, params.max_epoch, params.train_seed)

            grouped_sweep_ch = sweep_results_ch.groupTuple(by: 0).map { model_name, lrs, wds, files ->
                def runs = (0..<lrs.size()).collect { i -> [model_name, lrs[i], wds[i], files[i]] }
                runs.sort { a, b -> (a[1] <=> b[1]) ?: (a[2] <=> b[2]) }
                tuple(condition_label, model_name, runs)
            }

            best_hp_file_ch = SELECT_HP_COLBERT(grouped_sweep_ch, params.metric_for_hp, params.greater_is_better)
            best_hps_ch = PARSE_HP_COLBERT(best_hp_file_ch)
            best_hps_ch_parsed = best_hps_ch.splitCsv(header:true).map { row -> tuple(row.model_name, row.learning_rate, row.weight_decay) }

            test_ch = best_hps_ch_parsed
                .join(model_data_ch, by: 0)
                .combine(var_seeds_ch)
                .map { model_name, best_lr, best_wd, data_path, var_seed ->
                    tuple(data_path, model_name, best_lr, best_wd, var_seed, condition_label)
                }
        }

        TEST_BEST_COLBERT(test_ch, params.max_batch, params.max_epoch, params.train_seed, run_test_enabled)

        grouped_test_results = TEST_BEST_COLBERT.out.groupTuple(by: [0,1,2,3])
            .map { condition, model_name, lr, wd, seeds, result_dirs ->
                tuple(condition, model_name, lr, wd, params.var_seeds, result_dirs)
            }

        aggregated_results = AGGREGATE_TEST_RESULTS_COLBERT(grouped_test_results)

        if (run_stats_enabled && !combine_model_comparison_enabled) {
            stats_input_ch = aggregated_results
                .map { condition, model_name, lr, wd, agg_json ->
                    def safeModel = model_name.replaceAll('/', '-')
                    def label = "${safeModel}_lr_${lr}_wd_${wd}"
                    tuple(condition, label, agg_json)
                }
                .groupTuple(by: 0)
                .map { condition, labels, files -> tuple(condition, labels, files) }
                .filter { condition, labels, files -> labels.size() >= 2 }

            COMPARE_MODEL_VARIANTS_STATS_COLBERT(stats_input_ch)
            PLOT_MODEL_VARIANTS_FIGURES_COLBERT(stats_input_ch)
        }

    emit:
        aggregated_results = aggregated_results
}

process MERGE_SPLITS_COLBERT {
    label 'Orion'
    publishDir { "${params.results_finetune ?: params.results}/colbert_inputs/${model_name.replaceAll('/', '-')}" }, mode: 'copy'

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

process TRAIN_SWEEP_COLBERT {
    label 'LargeGPU'
    publishDir { "${params.results_finetune ?: params.results}/00-sweep/${condition}/${model_name.replaceAll('/', '-')}/lr_${learning_rate}_wd_${weight_decay}" }, mode: 'copy'

    input:
    tuple val(condition), val(model_name), val(learning_rate), val(weight_decay), path(datapath)
    val(max_batch)
    val(epochs)
    val(train_seed)

    output:
    tuple val(model_name), val(learning_rate), val(weight_decay), path("metrics.txt")

    script:
    def freeze_flag = (params.colbert_freeze_encoder == null ? false : params.colbert_freeze_encoder.toString().toBoolean()) ? "--freeze_encoder" : ""
    def grad_accum = params.gradient_accumulation_steps ?: 1
    def autoBatchFlag = (params.auto_batch_size == null || params.auto_batch_size.toString().toBoolean()) ? "--auto_batch_size" : ""
    def autoBatchMax = params.auto_batch_size_max ?: params.max_batch ?: 32
    def autoBatchSafety = params.auto_batch_size_safety_factor ?: 0.8
    def numWorkers = params.num_workers != null ? params.num_workers : 4
    def hpEvalSteps = params.hp_eval_steps ?: 50
    def lr_scheduler_type = params.lr_scheduler_type ?: "linear"
    def warmup_steps = params.warmup_steps ?: 0
    def earlyStoppingPatience = params.early_stopping_patience ?: 3
    def deterministicFlag = (params.deterministic_algorithms == null || params.deterministic_algorithms.toString().toBoolean()) ? "--deterministic_algorithms" : "--no_deterministic_algorithms"
    def allowTf32Flag = (params.allow_tf32 != null && params.allow_tf32.toString().toBoolean()) ? "--allow_tf32" : ""
    def matmulPrecision = params.matmul_precision ?: "highest"
    def use_peft_flag = params.use_peft ? "--use_peft" : ""
    def peft_rank = params.peft_rank ?: 8
    def peft_alpha = params.peft_alpha ?: 16
    def peft_dropout = params.peft_dropout ?: 0.05
    def peft_targets = params.peft_target_modules instanceof Collection ? params.peft_target_modules.collect { it.toString() } : []
    def peft_target_modules_flag = peft_targets ? "--peft_target_modules ${peft_targets.join(' ')}" : ""
    def subset_frac = params.hp_train_subset_frac ?: 1.0
    def subset_stratified = params.hp_train_subset_stratified ? "--train_subset_stratified" : ""
    """
    python ${params.scripts}/core/train_colbert_late_interaction.py \\
        --data_path ${datapath} \\
        --model_name "${model_name}" \\
        --text_col ${params.text_col} \\
        --label_description_path ${params.colbert_label_description_path} \\
        --query_max_length ${params.colbert_query_max_length} \\
        --doc_max_length ${params.colbert_doc_max_length} \\
        --colbert_dim ${params.colbert_projection_dim} \\
        --learning_rate ${learning_rate} \\
        --weight_decay ${weight_decay} \\
        --batch_size ${max_batch} \\
        ${autoBatchFlag} \\
        --auto_batch_size_max ${autoBatchMax} \\
        --auto_batch_size_safety_factor ${autoBatchSafety} \\
        --epochs ${epochs} \\
        --num_workers ${numWorkers} \\
        --lr_scheduler_type ${lr_scheduler_type} \\
        --warmup_steps ${warmup_steps} \\
        ${deterministicFlag} \\
        ${allowTf32Flag} \\
        --matmul_precision ${matmulPrecision} \\
        --logging_steps 50 \\
        --eval_steps ${hpEvalSteps} \\
        --early_stopping_patience ${earlyStoppingPatience} \\
        --gradient_accumulation_steps ${grad_accum} \\
        --train_seed ${train_seed} \\
        --var_seed ${train_seed} \\
        --output_dir . \\
        --train_subset_frac ${subset_frac} \\
        ${subset_stratified} \\
        ${use_peft_flag} \\
        --peft_rank ${peft_rank} \\
        --peft_alpha ${peft_alpha} \\
        --peft_dropout ${peft_dropout} \\
        ${peft_target_modules_flag} \\
        ${freeze_flag} \\
        --no_plot_pr
    """
}

process SELECT_HP_COLBERT {
    label 'Orion'
    publishDir { "${params.results_finetune ?: params.results}/01-sweep_summary/${condition}/${model_name.replaceAll('/', '-')}" }, mode: 'copy'

    input:
    tuple val(condition), val(model_name), val(input_tuples)
    val(metric_for_hp)
    val(greater_is_better)

    output:
    path("best_hparams.tsv")

    script:
    def greater_is_better_flag = greater_is_better ? "--greater_is_better" : ""
    """
    python ${params.scripts}/utils/select_best_hparams.py \\
        ${input_tuples} \\
        --metric_for_hp ${metric_for_hp} \\
        ${greater_is_better_flag}
    """
}

process PARSE_HP_COLBERT {
    label 'Orion'

    input:
    path(best_hparams_file)

    output:
    path 'best_hps.csv'

    script:
    """
    cat ${best_hparams_file} | tr '\\t' ',' > best_hps.csv
    """
}

process TEST_BEST_COLBERT {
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
    def freeze_flag = (params.colbert_freeze_encoder == null ? false : params.colbert_freeze_encoder.toString().toBoolean()) ? "--freeze_encoder" : ""
    def grad_accum = params.gradient_accumulation_steps ?: 1
    def autoBatchFlag = (params.auto_batch_size == null || params.auto_batch_size.toString().toBoolean()) ? "--auto_batch_size" : ""
    def autoBatchMax = params.auto_batch_size_max ?: params.max_batch ?: 32
    def autoBatchSafety = params.auto_batch_size_safety_factor ?: 0.8
    def numWorkers = params.num_workers != null ? params.num_workers : 4
    def evalSteps = params.eval_steps ?: 250
    def lr_scheduler_type = params.lr_scheduler_type ?: "linear"
    def warmup_steps = params.warmup_steps ?: 0
    def earlyStoppingPatience = params.early_stopping_patience ?: 3
    def deterministicFlag = (params.deterministic_algorithms == null || params.deterministic_algorithms.toString().toBoolean()) ? "--deterministic_algorithms" : "--no_deterministic_algorithms"
    def allowTf32Flag = (params.allow_tf32 != null && params.allow_tf32.toString().toBoolean()) ? "--allow_tf32" : ""
    def matmulPrecision = params.matmul_precision ?: "highest"
    def use_peft_flag = params.use_peft ? "--use_peft" : ""
    def peft_rank = params.peft_rank ?: 8
    def peft_alpha = params.peft_alpha ?: 16
    def peft_dropout = params.peft_dropout ?: 0.05
    def peft_targets = params.peft_target_modules instanceof Collection ? params.peft_target_modules.collect { it.toString() } : []
    def peft_target_modules_flag = peft_targets ? "--peft_target_modules ${peft_targets.join(' ')}" : ""
    """
    python ${params.scripts}/core/train_colbert_late_interaction.py \\
        --data_path ${datapath} \\
        --model_name "${model_name}" \\
        --text_col ${params.text_col} \\
        --label_description_path ${params.colbert_label_description_path} \\
        --query_max_length ${params.colbert_query_max_length} \\
        --doc_max_length ${params.colbert_doc_max_length} \\
        --colbert_dim ${params.colbert_projection_dim} \\
        --learning_rate ${best_lr} \\
        --weight_decay ${best_wd} \\
        --batch_size ${max_batch} \\
        ${autoBatchFlag} \\
        --auto_batch_size_max ${autoBatchMax} \\
        --auto_batch_size_safety_factor ${autoBatchSafety} \\
        --epochs ${epochs} \\
        --num_workers ${numWorkers} \\
        --lr_scheduler_type ${lr_scheduler_type} \\
        --warmup_steps ${warmup_steps} \\
        ${deterministicFlag} \\
        ${allowTf32Flag} \\
        --matmul_precision ${matmulPrecision} \\
        --logging_steps 50 \\
        --eval_steps ${evalSteps} \\
        --early_stopping_patience ${earlyStoppingPatience} \\
        --gradient_accumulation_steps ${grad_accum} \\
        --train_seed ${train_seed} \\
        --var_seed ${var_seed} \\
        --output_dir final_model \\
        ${use_peft_flag} \\
        --peft_rank ${peft_rank} \\
        --peft_alpha ${peft_alpha} \\
        --peft_dropout ${peft_dropout} \\
        ${peft_target_modules_flag} \\
        ${freeze_flag} \\
        ${calibrateFlag} \\
        --calibration_method ${params.calibration_method} \\
        --calibration_max_iter ${params.calibration_max_iter} \\
        --calibration_lr ${params.calibration_lr} \\
        --threshold_policy ${params.threshold_policy} \\
        --threshold_grid_step ${params.threshold_grid_step} \\
        --threshold_min ${params.threshold_min} \\
        --threshold_max ${params.threshold_max} \\
        --threshold_beta ${params.threshold_beta} \\
        ${plotFlag} \\
        --plot_dir ${params.plot_dir} \\
        ${run_test ? '--run_test' : ''}
    """
}

process AGGREGATE_TEST_RESULTS_COLBERT {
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

process COMPARE_MODEL_VARIANTS_STATS_COLBERT {
    label 'Orion'
    publishDir { "${params.results_finetune ?: params.results}/04-statistical_tests/${condition}" }, mode: 'copy'

    input:
    tuple val(condition), val(labels), path(metric_files)

    output:
    path("friedman_omnibus.tsv")
    path("pairwise_wilcoxon.tsv")
    path("model_summary.tsv")
    path("model_comparison_report.txt")

    script:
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

process PLOT_MODEL_VARIANTS_FIGURES_COLBERT {
    label 'Orion'
    publishDir { "${params.results_finetune ?: params.results}/05-figures/${condition}" }, mode: 'copy'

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
    def pairs = (0..<labels.size()).collect { i -> "'${labels[i]}=${metric_files[i].toString()}'" }
    def pairs_args = pairs.join(' ')
    def baseline_arg = params.plot_baseline_label ? "--baseline_label \"${params.plot_baseline_label}\"" : ""
    """
    python ${params.scripts}/utils/model_variants_plots.py \\
        ${pairs_args} \\
        --metrics test_auprc_micro test_auprc_macro test_f1_micro test_f1_macro \\
        --out_dir . \\
        ${baseline_arg}
    """
}
