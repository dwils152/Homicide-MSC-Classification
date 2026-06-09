#!/usr/bin/env nextflow
nextflow.enable.dsl=2

workflow SUPERVISED_FLANT5 {
    take:
        splits_ch

    main:
        def condition_label = 'baseline'
        def run_test_enabled = params.run_test == null ? true : params.run_test.toString().toBoolean()
        def flan_models_ch = Channel.from(params.model_names)
            .filter { model_name ->
                def model_lc = model_name.toLowerCase()
                model_lc.contains("flan-t5") || model_lc.contains("/t5")
            }
        def base_input_ch = flan_models_ch.combine(Channel.fromPath(params.data)).combine(splits_ch)
            .map { model_name, data, splits -> tuple(model_name, data, splits) }
        def merged_model_data_ch = MERGE_SPLITS_FLANT5(base_input_ch)
        def compress_prompts_enabled = params.flan_compress_prompts != null && params.flan_compress_prompts.toString().toBoolean()
        def model_data_ch = merged_model_data_ch
        if (compress_prompts_enabled) {
            COMPRESS_FLAN_PROMPTS(merged_model_data_ch)
            model_data_ch = COMPRESS_FLAN_PROMPTS.out.model_data
        }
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
            hp_for_sweep = Channel.from(params.learning_rates).combine(Channel.from(params.weight_decays))
            train_sweep_input = model_data_ch.combine(hp_for_sweep).map { model_name, datapath, lr, wd ->
                tuple(condition_label, model_name, lr, wd, datapath)
            }

            sweep_results_ch = TRAIN_SWEEP_FLANT5(
                train_sweep_input,
                params.max_batch,
                params.max_epoch,
                params.train_seed
            )

            grouped_sweep_ch = sweep_results_ch.groupTuple(by: 0).map { model_name, lrs, wds, files ->
                def runs = (0..<lrs.size()).collect { i -> [model_name, lrs[i], wds[i], files[i]] }
                runs.sort { a, b -> (a[1] <=> b[1]) ?: (a[2] <=> b[2]) }
                tuple(condition_label, model_name, runs)
            }

            best_hp_file_ch = SELECT_HP_FLANT5(grouped_sweep_ch, params.metric_for_hp, params.greater_is_better)
            best_hps_ch = PARSE_HP_FLANT5(best_hp_file_ch)
            best_hps_ch_parsed = best_hps_ch.splitCsv(header:true).map { row -> tuple(row.model_name, row.learning_rate, row.weight_decay) }

            test_ch = best_hps_ch_parsed
                .join(model_data_ch, by: 0)
                .combine(var_seeds_ch)
                .map { model_name, best_lr, best_wd, datapath, var_seed ->
                    tuple(datapath, model_name, best_lr, best_wd, var_seed, condition_label)
                }
        }

        TEST_BEST_FLANT5(
            test_ch,
            params.max_batch,
            params.max_epoch,
            params.train_seed,
            run_test_enabled
        )

        grouped_test_results = TEST_BEST_FLANT5.out.groupTuple(by: [0,1,2,3])
            .map { condition, model_name, lr, wd, seeds, result_dirs ->
                tuple(condition, model_name, lr, wd, params.var_seeds, result_dirs)
            }

        aggregated_results = AGGREGATE_TEST_RESULTS_FLANT5(grouped_test_results)

    emit:
        aggregated_results = aggregated_results
}

process MERGE_SPLITS_FLANT5 {
    label 'Orion'
    publishDir { "${params.results_finetune ?: params.results}/flant5_inputs/${model_name.replaceAll('/', '-')}" }, mode: 'copy'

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

process COMPRESS_FLAN_PROMPTS {
    label 'LargeGPU'
    publishDir { "${params.results_finetune ?: params.results}/flant5_compressed_inputs/${model_name.replaceAll('/', '-')}/tokens_${params.flan_compression_target_tokens ?: params.flan_prompt_text_max_length ?: params.flan_max_length ?: params.default_max_length ?: 512}" }, mode: 'copy'

    input:
    tuple val(model_name), path(datapath)

    output:
    tuple val(model_name), path("split_data_compressed.csv"), emit: model_data
    path "prompt_compression_manifest.json", emit: manifest

    script:
    def targetTokens = params.flan_compression_target_tokens ?: params.flan_prompt_text_max_length ?: params.flan_max_length ?: params.default_max_length ?: 512
    def outputColumn = params.flan_compressed_prompt_col ?: "FlanPromptCompressed"
    def compressorModel = params.flan_compression_model_name ?: "google/flan-t5-small"
    def compressorMaxInput = params.flan_compression_max_input_length ?: 1024
    def maxSourceChunks = params.flan_compression_max_source_chunks ?: 8
    def compressionBatch = params.flan_compression_batch_size ?: 4
    def compressionBeams = params.flan_compression_num_beams ?: 1
    """
    python ${params.scripts}/utils/compress_flan_prompts.py \\
        --input_csv ${datapath} \\
        --output_csv split_data_compressed.csv \\
        --manifest prompt_compression_manifest.json \\
        --text_col ${params.text_col} \\
        --label_description_path ${params.colbert_label_description_path} \\
        --target_tokenizer_name "${model_name}" \\
        --compressor_model_name "${compressorModel}" \\
        --target_tokens ${targetTokens} \\
        --output_column ${outputColumn} \\
        --compressor_max_input_length ${compressorMaxInput} \\
        --max_source_chunks ${maxSourceChunks} \\
        --batch_size ${compressionBatch} \\
        --num_beams ${compressionBeams}
    """
}

process TRAIN_SWEEP_FLANT5 {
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
    def grad_accum = params.gradient_accumulation_steps ?: 1
    def lr_scheduler_type = params.lr_scheduler_type ?: "linear"
    def warmup_steps = params.warmup_steps ?: 0
    def autoBatchFlag = (params.auto_batch_size == null || params.auto_batch_size.toString().toBoolean()) ? "--auto_batch_size" : ""
    def autoBatchMax = params.auto_batch_size_max ?: params.max_batch ?: 32
    def autoBatchSafety = params.auto_batch_size_safety_factor ?: 0.8
    def hpEvalSteps = params.hp_eval_steps ?: 50
    def earlyStoppingPatience = params.early_stopping_patience ?: 3
    def deterministicFlag = (params.deterministic_algorithms == null || params.deterministic_algorithms.toString().toBoolean()) ? "--deterministic_algorithms" : "--no_deterministic_algorithms"
    def allowTf32Flag = (params.allow_tf32 != null && params.allow_tf32.toString().toBoolean()) ? "--allow_tf32" : ""
    def matmulPrecision = params.matmul_precision ?: "highest"
    def flanPromptMode = params.flan_prompt_mode ?: "narrative_vector"
    def flanPromptVariant = params.flan_prompt_variant ?: "compact_label_definition"
    def includeLabelFlag = (params.flan_include_label_name == null || params.flan_include_label_name.toString().toBoolean()) ? "--include_label_name" : "--exclude_label_name"
    def flanNarrativeLengthFlag = params.flan_narrative_max_length != null ? "--narrative_max_length ${params.flan_narrative_max_length}" : ""
    def flanChunkFlag = (params.flan_chunk_long_narratives != null && params.flan_chunk_long_narratives.toString().toBoolean()) ? "--chunk_long_narratives" : ""
    def flanChunkStrideFlag = params.flan_chunk_stride_tokens != null ? "--chunk_stride_tokens ${params.flan_chunk_stride_tokens}" : ""
    def effectivePromptTextCol = params.flan_prompt_text_col ?: ((params.flan_compress_prompts != null && params.flan_compress_prompts.toString().toBoolean()) ? (params.flan_compressed_prompt_col ?: "FlanPromptCompressed") : null)
    def effectivePromptTextMax = params.flan_prompt_text_max_length ?: params.flan_compression_target_tokens
    def flanPromptTextFlag = effectivePromptTextCol ? "--prompt_text_col ${effectivePromptTextCol}" : ""
    def flanPromptTextMaxFlag = effectivePromptTextMax != null ? "--prompt_text_max_length ${effectivePromptTextMax}" : ""
    def flanNumWorkers = params.flan_num_workers != null ? params.flan_num_workers : 4
    def flanCacheFlag = (params.flan_cache_tokenization == null || params.flan_cache_tokenization.toString().toBoolean()) ? "--cache_tokenization" : "--no_cache_tokenization"
    def flanGradientCheckpointingFlag = (params.flan_gradient_checkpointing == null || params.flan_gradient_checkpointing.toString().toBoolean()) ? "--gradient_checkpointing" : ""
    def flanProgressSteps = params.flan_progress_steps != null ? params.flan_progress_steps : 25
    def flanPredictProgressBatches = params.flan_predict_progress_batches != null ? params.flan_predict_progress_batches : 25
    def flanProgressIntervalNarratives = params.flan_progress_interval_narratives != null ? params.flan_progress_interval_narratives : 500
    def flanDataParallelGpus = params.flan_num_gpus != null ? params.flan_num_gpus : 1
    def use_peft_flag = params.use_peft ? "--use_peft" : ""
    def peft_rank = params.peft_rank ?: 8
    def peft_alpha = params.peft_alpha ?: 16
    def peft_dropout = params.peft_dropout ?: 0.05
    def peft_targets = params.peft_target_modules instanceof Collection ? params.peft_target_modules.collect { it.toString() } : []
    def peft_target_modules_flag = peft_targets ? "--peft_target_modules ${peft_targets.join(' ')}" : ""
    def subset_stratified = params.hp_train_subset_stratified ? "--train_subset_stratified" : ""
    """
    python ${params.scripts}/core/train_flant5.py \\
        --data_path ${datapath} \\
        --model_name "${model_name}" \\
        --text_col ${params.text_col} \\
        --label_description_path ${params.colbert_label_description_path} \\
        --prompt_mode ${flanPromptMode} \\
        --max_length ${params.flan_max_length ?: params.default_max_length ?: 512} \\
        ${flanNarrativeLengthFlag} \\
        --prompt_variant ${flanPromptVariant} \\
        ${includeLabelFlag} \\
        ${flanChunkFlag} \\
        ${flanChunkStrideFlag} \\
        ${flanPromptTextFlag} \\
        ${flanPromptTextMaxFlag} \\
        --max_chunks_per_pair ${params.flan_max_chunks_per_pair ?: 8} \\
        --sampler_mode ${params.flan_sampler_mode ?: 'uniform'} \\
        --learning_rate ${learning_rate} \\
        --weight_decay ${weight_decay} \\
        --batch_size ${max_batch} \\
        ${autoBatchFlag} \\
        --auto_batch_size_max ${autoBatchMax} \\
        --auto_batch_size_safety_factor ${autoBatchSafety} \\
        --gradient_accumulation_steps ${grad_accum} \\
        ${flanGradientCheckpointingFlag} \\
        --data_parallel_gpus ${flanDataParallelGpus} \\
        ${use_peft_flag} \\
        --peft_rank ${peft_rank} \\
        --peft_alpha ${peft_alpha} \\
        --peft_dropout ${peft_dropout} \\
        ${peft_target_modules_flag} \\
        --epochs ${epochs} \\
        --num_workers ${flanNumWorkers} \\
        --lr_scheduler_type ${lr_scheduler_type} \\
        --warmup_steps ${warmup_steps} \\
        ${deterministicFlag} \\
        ${allowTf32Flag} \\
        --matmul_precision ${matmulPrecision} \\
        --logging_steps 50 \\
        --eval_steps ${hpEvalSteps} \\
        --progress_steps ${flanProgressSteps} \\
        --predict_progress_batches ${flanPredictProgressBatches} \\
        --progress_interval_narratives ${flanProgressIntervalNarratives} \\
        --early_stopping_patience ${earlyStoppingPatience} \\
        --train_seed ${train_seed} \\
        --var_seed ${train_seed} \\
        --output_dir . \\
        --train_subset_frac ${params.hp_train_subset_frac ?: 1.0} \\
        ${subset_stratified} \\
        ${flanCacheFlag} \\
        --no_plot_pr
    """
}

process SELECT_HP_FLANT5 {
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

process PARSE_HP_FLANT5 {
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

process TEST_BEST_FLANT5 {
    label 'LargeGPU'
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
    def grad_accum = params.gradient_accumulation_steps ?: 1
    def lr_scheduler_type = params.lr_scheduler_type ?: "linear"
    def warmup_steps = params.warmup_steps ?: 0
    def autoBatchFlag = (params.auto_batch_size == null || params.auto_batch_size.toString().toBoolean()) ? "--auto_batch_size" : ""
    def autoBatchMax = params.auto_batch_size_max ?: params.max_batch ?: 32
    def autoBatchSafety = params.auto_batch_size_safety_factor ?: 0.8
    def evalSteps = params.eval_steps ?: 250
    def earlyStoppingPatience = params.early_stopping_patience ?: 3
    def deterministicFlag = (params.deterministic_algorithms == null || params.deterministic_algorithms.toString().toBoolean()) ? "--deterministic_algorithms" : "--no_deterministic_algorithms"
    def allowTf32Flag = (params.allow_tf32 != null && params.allow_tf32.toString().toBoolean()) ? "--allow_tf32" : ""
    def matmulPrecision = params.matmul_precision ?: "highest"
    def flanPromptMode = params.flan_prompt_mode ?: "narrative_vector"
    def flanPromptVariant = params.flan_prompt_variant ?: "compact_label_definition"
    def includeLabelFlag = (params.flan_include_label_name == null || params.flan_include_label_name.toString().toBoolean()) ? "--include_label_name" : "--exclude_label_name"
    def flanNarrativeLengthFlag = params.flan_narrative_max_length != null ? "--narrative_max_length ${params.flan_narrative_max_length}" : ""
    def flanChunkFlag = (params.flan_chunk_long_narratives != null && params.flan_chunk_long_narratives.toString().toBoolean()) ? "--chunk_long_narratives" : ""
    def flanChunkStrideFlag = params.flan_chunk_stride_tokens != null ? "--chunk_stride_tokens ${params.flan_chunk_stride_tokens}" : ""
    def effectivePromptTextCol = params.flan_prompt_text_col ?: ((params.flan_compress_prompts != null && params.flan_compress_prompts.toString().toBoolean()) ? (params.flan_compressed_prompt_col ?: "FlanPromptCompressed") : null)
    def effectivePromptTextMax = params.flan_prompt_text_max_length ?: params.flan_compression_target_tokens
    def flanPromptTextFlag = effectivePromptTextCol ? "--prompt_text_col ${effectivePromptTextCol}" : ""
    def flanPromptTextMaxFlag = effectivePromptTextMax != null ? "--prompt_text_max_length ${effectivePromptTextMax}" : ""
    def flanNumWorkers = params.flan_num_workers != null ? params.flan_num_workers : 4
    def flanCacheFlag = (params.flan_cache_tokenization == null || params.flan_cache_tokenization.toString().toBoolean()) ? "--cache_tokenization" : "--no_cache_tokenization"
    def flanGradientCheckpointingFlag = (params.flan_gradient_checkpointing == null || params.flan_gradient_checkpointing.toString().toBoolean()) ? "--gradient_checkpointing" : ""
    def flanProgressSteps = params.flan_progress_steps != null ? params.flan_progress_steps : 25
    def flanPredictProgressBatches = params.flan_predict_progress_batches != null ? params.flan_predict_progress_batches : 25
    def flanProgressIntervalNarratives = params.flan_progress_interval_narratives != null ? params.flan_progress_interval_narratives : 500
    def flanDataParallelGpus = params.flan_num_gpus != null ? params.flan_num_gpus : 1
    def use_peft_flag = params.use_peft ? "--use_peft" : ""
    def peft_rank = params.peft_rank ?: 8
    def peft_alpha = params.peft_alpha ?: 16
    def peft_dropout = params.peft_dropout ?: 0.05
    def peft_targets = params.peft_target_modules instanceof Collection ? params.peft_target_modules.collect { it.toString() } : []
    def peft_target_modules_flag = peft_targets ? "--peft_target_modules ${peft_targets.join(' ')}" : ""
    """
    python ${params.scripts}/core/train_flant5.py \\
        --data_path ${datapath} \\
        --model_name "${model_name}" \\
        --text_col ${params.text_col} \\
        --label_description_path ${params.colbert_label_description_path} \\
        --prompt_mode ${flanPromptMode} \\
        --max_length ${params.flan_max_length ?: params.default_max_length ?: 512} \\
        ${flanNarrativeLengthFlag} \\
        --prompt_variant ${flanPromptVariant} \\
        ${includeLabelFlag} \\
        ${flanChunkFlag} \\
        ${flanChunkStrideFlag} \\
        ${flanPromptTextFlag} \\
        ${flanPromptTextMaxFlag} \\
        --max_chunks_per_pair ${params.flan_max_chunks_per_pair ?: 8} \\
        --sampler_mode ${params.flan_sampler_mode ?: 'uniform'} \\
        --learning_rate ${best_lr} \\
        --weight_decay ${best_wd} \\
        --batch_size ${max_batch} \\
        ${autoBatchFlag} \\
        --auto_batch_size_max ${autoBatchMax} \\
        --auto_batch_size_safety_factor ${autoBatchSafety} \\
        --gradient_accumulation_steps ${grad_accum} \\
        ${flanGradientCheckpointingFlag} \\
        --data_parallel_gpus ${flanDataParallelGpus} \\
        ${use_peft_flag} \\
        --peft_rank ${peft_rank} \\
        --peft_alpha ${peft_alpha} \\
        --peft_dropout ${peft_dropout} \\
        ${peft_target_modules_flag} \\
        --epochs ${epochs} \\
        --num_workers ${flanNumWorkers} \\
        --lr_scheduler_type ${lr_scheduler_type} \\
        --warmup_steps ${warmup_steps} \\
        ${deterministicFlag} \\
        ${allowTf32Flag} \\
        --matmul_precision ${matmulPrecision} \\
        --logging_steps 50 \\
        --eval_steps ${evalSteps} \\
        --progress_steps ${flanProgressSteps} \\
        --predict_progress_batches ${flanPredictProgressBatches} \\
        --progress_interval_narratives ${flanProgressIntervalNarratives} \\
        --early_stopping_patience ${earlyStoppingPatience} \\
        --train_seed ${train_seed} \\
        --var_seed ${var_seed} \\
        --output_dir final_model \\
        --logging_dir runs \\
        ${flanCacheFlag} \\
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

process AGGREGATE_TEST_RESULTS_FLANT5 {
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
