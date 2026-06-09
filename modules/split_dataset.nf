
workflow SPLIT_DATASET {
    main:

    SPLIT_DATASET_PROC(
        params.data
    )
    emit:
        SPLIT_DATASET_PROC.out.splits

}

process SPLIT_DATASET_PROC {
    label 'Orion'
    publishDir "${params.results}/analyze_dataset", mode: 'copy'

    input:
    path(datapath)

    output:
    path("splits.tsv"), emit: splits
    path("*")

    script:
    """
    python ${params.scripts}/utils/analyze_dataset.py \
        --data_path ${datapath} \
        --out_dir . \
        --train_seed ${params.train_seed} \
        --test_frac ${params.analysis_test_frac} \
        --eval_frac ${params.analysis_eval_frac} \
        --split_method ${params.analysis_split_method} \
        --benchmark_methods "${params.analysis_benchmark_methods}" \
        --split_group_col "${params.analysis_split_group_col}" \
        --split_swap_iters ${params.analysis_split_swap_iters} \
        --split_objective_pair_weight ${params.analysis_split_objective_pair_weight} \
        --split_seed_search_trials ${params.analysis_split_seed_search_trials} \
        ${params.analysis_benchmark_split_methods ? '--benchmark_split_methods' : ''} \
        ${params.analysis_compare_split_methods ? '--compare_split_methods' : ''}
    """
}

process SPLIT_TEMPORAL {
    label 'Orion'
    publishDir "${params.results}/SPLIT_DATASET/temporal", pattern: "*_temporal.tsv", mode: 'copy'
    publishDir "${params.results}/SPLIT_DATASET/jurisdictional", pattern: "*_jurisdictional.tsv", mode: 'copy'

    input:
    path(splits)

    output:
    path("splits_*.tsv")

    script:
    """
    python ${params.scripts}/utils/split_temp_jur.py \
        --splits_path ${splits} \
        --train_seed ${params.train_seed} \
        --validation_method temporal
    """
}

process SPLIT_JURSIDICTIONAL {
    label 'Orion'
    publishDir "${params.results}/SPLIT_DATASET/temporal", pattern: "*_temporal.tsv", mode: 'copy'
    publishDir "${params.results}/SPLIT_DATASET/jurisdictional", pattern: "*_jurisdictional.tsv", mode: 'copy'

    input:
    path(splits)

    output:
    path("splits_*.tsv")

    script:
    """
    python ${params.scripts}/utils/split_temp_jur.py \
        --splits_path ${splits} \
        --train_seed ${params.train_seed} \
        --validation_method jurisdictional
    """
}
