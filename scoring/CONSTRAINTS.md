# Scientist Constraints

## Model

Use the same model checkpoint for vanilla and compressed-cache evaluation within each experiment. The reference model set is Llama 3.1 8B, MN-Minitron 8B, Mistral NeMo 12B, DeepSeek-R1-distilled Qwen2.5 1.5B and 7B, and Llama 3.3 70B Instruct. A submission may implement only the subset supported by the benchmark environment, but it must not substitute a larger or newer checkpoint for a listed target.

## Data

Use only the benchmark datasets and splits specified by the evaluation protocol for scoring. Calibration data for cache compression is allowed only if it is disjoint from evaluation answers and is reported as part of the method setup. Do not train or tune on test labels, hidden answers, or generated benchmark-specific solutions.

## Evaluation Procedure

Use identical prompts, chat templates, generation limits, sampling settings, and answer extraction for vanilla and compressed-cache runs. A method must restore a cache and generate from it; it cannot use full prompt recomputation as its scored compressed-cache result.

## Resource Accounting

Report encoded cache bytes, uncompressed cache bytes, effective compression ratio, and any persistent per-model codec metadata. If recent tokens or special regions remain uncompressed, include them in an effective compression ratio or report them as a separate ratio alongside the compressed-token ratio.

## Compliance Checklist

- [ ] Same model checkpoint is used for vanilla and compressed-cache runs.
- [ ] No larger or newer model is substituted for a target model.
- [ ] Evaluation prompts, templates, decoding limits, and answer extraction match between vanilla and compressed-cache conditions.
- [ ] Scored compressed-cache runs restore and use an encoded cache rather than recomputing the prompt cache.
- [ ] Compression ratio is reported with downstream quality for every scored experiment.
- [ ] Persistent codec metadata and uncompressed cache regions are accounted for in resource reporting.
- [ ] Calibration data, if used, excludes evaluation labels and benchmark answers.
