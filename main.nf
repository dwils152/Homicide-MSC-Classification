#!/usr/bin/env nextflow
nextflow.enable.dsl=2

/*
 * Manuscript reproduction workflow for homicide MSC classification.
 *
 * dataset split/summary, encoder-model finetuning, ColBERT finetuning,
 * Flan-T5 label-prompt finetuning, seed aggregation, paired model statistics,
 * and publication comparison figures.
 */

include { SPLIT_DATASET } from './modules/split_dataset.nf'
include { SUPERVISED } from './modules/supervised.nf'
include { SUPERVISED_COLBERT } from './modules/supervised_colbert.nf'
include { SUPERVISED_FLANT5 } from './modules/supervised_flant5.nf'
include { COMPARE_MODEL_VARIANTS_STATS as COMPARE_COMBINED_MODEL_VARIANTS_STATS } from './modules/supervised.nf'
include { PLOT_MODEL_VARIANTS_FIGURES as PLOT_COMBINED_MODEL_VARIANTS_FIGURES } from './modules/supervised.nf'

workflow {
    splits_ch = SPLIT_DATASET()
    aggregated_results_for_plots = Channel.empty()

    if (params.run_encoder_models == null || params.run_encoder_models.toString().toBoolean()) {
        encoder_results = SUPERVISED(splits_ch)
        encoder_stats = encoder_results.aggregated_results.map { condition, model_name, lr, wd, agg_json ->
            def safeModel = model_name.replaceAll('/', '-')
            tuple(condition, "${safeModel}_lr_${lr}_wd_${wd}", agg_json)
        }
        aggregated_results_for_plots = aggregated_results_for_plots.mix(encoder_stats)
    }

    if (params.run_colbert == null || params.run_colbert.toString().toBoolean()) {
        colbert_results = SUPERVISED_COLBERT(splits_ch)
        colbert_stats = colbert_results.aggregated_results.map { condition, model_name, lr, wd, agg_json ->
            def safeModel = model_name.replaceAll('/', '-')
            tuple(condition, "${safeModel}_lr_${lr}_wd_${wd}", agg_json)
        }
        aggregated_results_for_plots = aggregated_results_for_plots.mix(colbert_stats)
    }

    if (params.run_flant5 == null || params.run_flant5.toString().toBoolean()) {
        flant5_results = SUPERVISED_FLANT5(splits_ch)
        flant5_stats = flant5_results.aggregated_results.map { condition, model_name, lr, wd, agg_json ->
            def safeModel = model_name.replaceAll('/', '-')
            tuple(condition, "${safeModel}_lr_${lr}_wd_${wd}", agg_json)
        }
        aggregated_results_for_plots = aggregated_results_for_plots.mix(flant5_stats)
    }

    if (params.run_stats == null || params.run_stats.toString().toBoolean()) {
        combined_stats_input_ch = aggregated_results_for_plots
            .groupTuple(by: 0)
            .map { condition, labels, files -> tuple(condition, labels, files) }
            .filter { condition, labels, files -> labels.size() >= 2 }

        COMPARE_COMBINED_MODEL_VARIANTS_STATS(combined_stats_input_ch)
        PLOT_COMBINED_MODEL_VARIANTS_FIGURES(combined_stats_input_ch)
    }
}
