#!/usr/bin/env nextflow
nextflow.enable.dsl=2

/*
 * Secondary temporal and jurisdictional analyses for the best-performing
 * manuscript model variant, DeBERTa.
 */

include { SPLIT_DATASET } from './modules/split_dataset.nf'
include { SPLIT_TEMPORAL } from './modules/split_dataset.nf'
include { SPLIT_JURSIDICTIONAL } from './modules/split_dataset.nf'
include { SUPERVISED } from './modules/supervised.nf'

workflow {
    method = params.generalization_method.toString().toLowerCase()
    if (!(method in ["temporal", "jurisdictional"])) {
        error "params.generalization_method must be 'temporal' or 'jurisdictional'; got '${params.generalization_method}'"
    }

    base_splits_ch = SPLIT_DATASET()
    if (method == "temporal") {
        generalization_splits_ch = SPLIT_TEMPORAL(base_splits_ch)
    } else {
        generalization_splits_ch = SPLIT_JURSIDICTIONAL(base_splits_ch)
    }
    SUPERVISED(generalization_splits_ch)
}
