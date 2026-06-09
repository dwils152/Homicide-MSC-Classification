#!/usr/bin/env nextflow
nextflow.enable.dsl=2

/*
 * SHAP explanation workflow for a trained DeBERTa model directory.
 */


include { SHAP } from './modules/shap.nf'

workflow {
    model_ch = Channel.value(file(params.model))
    data_ch = Channel.value(file(params.data))
    splits_ch = Channel.value(file(params.splits))
    SHAP(model_ch, data_ch, splits_ch)
}
