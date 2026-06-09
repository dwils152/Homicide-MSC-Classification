nextflow.enable.dsl=2

workflow SHAP {
    take:
        model_ch
        data_path
        splits_path

    main:
        RUN_SHAP(model_ch, data_path, splits_path)
}

process RUN_SHAP {
    label 'GPU'
    publishDir "${params.results}/shap/", mode: 'copy'

    input:
    path(model_dir)
    path(data_path)
    path(splits_path)

    output:
    path "*"

    script:
    def strat_flag = params.shap_stratified_force_plots ? "--stratified_force_plots \\\n        " : ""
    def publication_enabled = params.shap_publication_export == null ? true : params.shap_publication_export.toString().toBoolean()
    def raw_save_requested = params.shap_save_raw_values == null ? true : params.shap_save_raw_values.toString().toBoolean()
    def raw_save_needed = raw_save_requested || publication_enabled
    def raw_save_flag = raw_save_needed ? "" : "--skip_raw_shap_save \\\n        "
    def publication_all_cases_flag = (params.shap_publication_use_all_explained_cases == null ? false : params.shap_publication_use_all_explained_cases.toString().toBoolean()) ? "--use_all_explained_cases \\\n        " : ""
    def publication_cmd = publication_enabled ? """
    python ${params.scripts}/utils/publish_shap_summary.py \\
        --shap_npz ./shap_values.npz \\
        --config_json ./shap_config.json \\
        --out_dir ./${params.shap_publication_outdir} \\
        --phrase_max_len ${params.shap_publication_phrase_max_len} \\
        --spans_per_example ${params.shap_publication_spans_per_example} \\
        --min_token_support ${params.shap_publication_min_token_support} \\
        --min_phrase_support ${params.shap_publication_min_phrase_support} \\
        --top_k_per_label ${params.shap_publication_top_k_per_label} \\
        ${publication_all_cases_flag}
    """ : ""
    """
    python ${params.scripts}/utils/run_shap.py \\
        --model_dir ${model_dir} \\
        --data_path ${data_path} \\
        --splits_path ${splits_path} \\
        --out_dir . \\
        --text_col ${params.text_col} \\
        --id_col ${params.id_col} \\
        --explain_split "${params.shap_explain_split}" \\
        --background_split "${params.shap_background_split}" \\
        --background_size ${params.shap_background_size} \\
        --per_label_pos ${params.shap_per_label_pos} \\
        --per_label_neg ${params.shap_per_label_neg} \\
        --max_total_examples ${params.shap_max_total_examples} \\
        --rare_prevalence ${params.shap_rare_prevalence} \\
        --rare_min_positives ${params.shap_rare_min_positives} \\
        --rare_k_each ${params.shap_rare_k_each} \\
        --threshold_policy "${params.shap_threshold_policy}" \\
        --threshold_grid_step ${params.shap_threshold_grid_step} \\
        --phrase_max_len ${params.shap_phrase_max_len} \\
        --spans_per_example ${params.shap_spans_per_example} \\
        --top_k_tokens ${params.shap_top_k_tokens} \\
        --top_k_phrases ${params.shap_top_k_phrases} \\
        --force_plot_examples ${params.shap_force_plot_examples} \\
        ${raw_save_flag}${strat_flag}--stratified_force_k_each ${params.shap_stratified_force_k_each} \\
        --stratified_force_outdir "${params.shap_stratified_force_outdir}" \\
        --seed ${params.train_seed} \\
        --device "auto"

    ${publication_cmd}
    """
}
