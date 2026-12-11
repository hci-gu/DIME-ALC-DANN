# Speech-based intoxication classification

## Data

- **Task.** Predict whether an utterance belongs to the intoxicated or non-intoxicated condition. The model produces one score per utterance.
- **Alcohol Language Corpus (ALC).** Uses corpus annotations for class labels and blood alcohol concentration (BAC). The loader excludes the separate `cna` control class. ALC is the default for DANN training and standalone evaluation and is the dataset for the MLP baseline. [ALC loader](../alc_data.py)
- **SE-DAC218.** Uses corpus condition labels and averages BAC measurements taken before and after the session. SE-DAC218 is the default fine-tuning target and also supports training from scratch. [SE-DAC218 loader](../dac218_data.py)
- **GU.** Uses filtered audio from two internal cohorts. The cohort supplies the class label, each speaker belongs to one class, and measured BAC is unavailable. The loader splits speakers within each cohort to keep both classes in every partition. [GU loader](../gu_data.py)
- **Preprocessing.** OpenSMILE extracts 6,373 ComParE 2016 functionals per utterance. The loaders verify cached features against audio file hashes. An optional BAC cutoff for ALC and SE-DAC218 excludes recordings with positive BAC below the cutoff and retains zero-BAC recordings. The cutoff controls sample eligibility while the corpus annotations supply class labels. [Cache setup](../README.md#datasets-and-feature-caches)
- **Mini-conclusion.** The three datasets share the same acoustic representation, but their labeling and cohort designs affect what within-corpus and cross-corpus results can establish.

## Data statistics

- **Local dataset snapshot.** Counts come from the current loaders with no BAC cutoff. Class counts are listed as non-intoxicated and intoxicated.
  - **ALC.** 14,580 utterances from 162 speakers (9,720 and 4,860). Median BAC among intoxicated utterances was 0.88‰ (range 0.23–1.75‰).
  - **SE-DAC218.** 1,344 utterances from 21 speakers (413 and 931). Median BAC among intoxicated utterances was 0.755‰ (range 0.04–1.49‰).
  - **GU.** 175 utterances from 18 speakers (102 and 73).
- **Example partition sizes.** With split seed 1999, counts below give utterances and speakers for training, validation, and test, in that order.
  - **ALC.** 10,170 / 113, 2,160 / 24, and 2,250 / 25. The test set contains 1,500 non-intoxicated and 750 intoxicated utterances.
  - **SE-DAC218.** 785 / 14, 153 / 3, and 406 / 4. The test set contains 87 non-intoxicated and 319 intoxicated utterances.
  - **GU.** 140 / 12, 2 / 2, and 33 / 4. The test set contains 28 non-intoxicated and 5 intoxicated utterances. The GU runs below use other seeds.

- **Mini-conclusion.** The local corpora differ substantially in speaker count and class balance. Report both counts for every test split, especially for GU and SE-DAC218.

## Architecture

- **Feature extractor.** An MLP maps the 6,373 features through 256 hidden units to an eight-dimensional embedding. The default hidden layer uses GELU and dropout of 0.4.
- **Intoxication classifier.** The classifier maps the embedding through 128 hidden units to a single logit. Its hidden layer uses GELU and dropout of 0.1. A sigmoid converts the logit to the score used for classification.
- **Speaker discriminator.** The discriminator has two 32-unit hidden layers with layer normalization, GELU, and dropout of 0.4. Its output has one logit per training speaker. A gradient reversal layer multiplies the speaker gradient reaching the extractor by −α, encouraging the extractor to retain information about intoxication while reducing information useful for identifying training speakers.
- **MLP baseline.** The ALC baseline maps 6,373 inputs through 128 hidden units with batch normalization, ReLU, and dropout of 0.5, then outputs one intoxication logit. The zero-weight DANN control in the results provides a closer architectural comparison for the effect of gradient reversal. [Model definitions](../model.py) · [DANN defaults](../params.py) · [Baseline setup](../baseline.py)
- **Mini-conclusion.** The speaker branch acts on the shared embedding during training. Inference uses the extractor and intoxication classifier.

## Training and fine-tuning

- **Speaker-disjoint partitions.** Training, validation, and test use approximately 70%, 15%, and 15% of each corpus’s speakers. Feature means and standard deviations are estimated from training utterances and reused for validation and test.
- **Training objective.** The model sums binary cross-entropy for intoxication and cross-entropy for speaker identification. By default, the positive class receives a weight equal to the ratio of negative to positive training utterances, and the speaker loss uses label smoothing of 0.15.
- **Default settings.** The current code uses up to 50 epochs, a batch size of 512, RMSprop with learning rate 5.67 × 10⁻⁵, and constant gradient reversal strength α = 1.5. Validation balanced accuracy drives learning-rate reduction on a plateau and selection of the best epoch. Optuna can search for hyperparameters using validation performance. Historical runs have their own logged settings. [Training entry point](../main.py) · [Defaults](../params.py) · [Training loop](../train.py)
- **Fine-tuning.** The target run starts with the source extractor and classifier weights and a new discriminator for target training speakers. All branches are updated on the target training split. The extractor learning rate is 10⁻⁵, and both heads use 5 × 10⁻⁵. Normalization is recomputed from target training utterances. [Fine-tuning workflow](../finetune.py)
- **Mini-conclusion.** Held-out speakers are kept out of feature normalization and model fitting. Fine-tuning requires labeled target training data.

## Evaluation

- **Threshold selection.** Select the probability threshold that maximizes positive-class F1 on validation utterances, then apply that threshold to test predictions. Standalone evaluation loads the normalization and threshold from the saved checkpoint.
- **Evaluation settings.** Same-corpus evaluation can select the test speakers saved in the checkpoint. Cross-corpus evaluation can score all eligible utterances in the target corpus. A fine-tuned model is evaluated on held-out target speakers.
- **Metrics.** The code reports utterance-level balanced accuracy, AUROC, F1, accuracy, precision, sensitivity, specificity, and confusion counts. Balanced accuracy is the mean of sensitivity and specificity. AUROC measures ranking across thresholds.
- **Diagnostics.** Standalone evaluation can plot score distributions, error patterns by duration and speaker, and BAC-related performance where BAC is measured. Individual GU speakers have one class, so their per-speaker balanced accuracy is unavailable. The repository also contains exploratory [t-SNE plots](../figures/tsne-all-by-dataset-and-condition-aggregated.png) of OpenSMILE features. [Evaluation entry point](../evaluation.py) · [Diagnostic plots](../utils/figure_logging.py)
- **Mini-conclusion.** Read balanced accuracy and AUROC alongside F1 and confusion counts. The three metrics capture different aspects of performance under class imbalance.

## Results from local MLflow runs

- **ALC adversarial comparison.** Six logged runs used a fixed speaker split (seed 1999, 25 test speakers, 2,250 test utterances), three matched model seeds (1999–2001), and a 100-epoch budget. They shared a five-layer extractor with a 1,024-dimensional embedding, heads with hidden widths of 64 (classifier) and 256 (speaker discriminator), and model selection by validation AUROC. These are historical settings. Values below are mean ± sample standard deviation across seeds. Balanced accuracy and its standard deviation are expressed on the percentage scale.
  - **Zero-weight control.** Balanced accuracy 73.69 ± 0.76%, AUROC 0.824 ± 0.002, F1 0.650 ± 0.010. MLflow run IDs begin with `964658e4`, `e9ae31f9`, and `7b34502c`.
  - **DANN with constant α = 0.25.** Balanced accuracy 73.87 ± 0.84%, AUROC 0.824 ± 0.003, F1 0.654 ± 0.009. Run IDs begin with `6d39ca9b`, `f6a37498`, and `62e612fe`.
  - **Observed difference.** Mean balanced accuracy increased by 0.18 percentage points. The change favored DANN in two of the three seed pairs. These runs give seed variation on one test split.
- **ALC MLP baseline.** The logged `chill-wasp-197` run reached 72.53% balanced accuracy, 0.822 AUROC, and 0.634 F1 on 2,250 utterances (run `a63757fd`).
- **SE-DAC218.**
  - **Training from scratch.** `dann-e8d4a946` scored 50.42% balanced accuracy, 0.481 AUROC, and 0.880 F1 on 406 test utterances. It detected 318 of 319 positives and correctly classified 1 of 87 negatives (run `845d0cfa`).
  - **Direct transfer from ALC.** `dann-2f41307f` scored 50.88% balanced accuracy, 0.507 AUROC, and 0.608 F1 across 1,344 SE-DAC218 utterances (evaluation run `f4ca0194`, target identified in the MLflow run note).
  - **Fine-tuning from ALC.** `suave-hare-874` scored 49.76% balanced accuracy, 0.614 AUROC, and 0.911 F1 on 244 target test utterances. It detected 204 of 205 positives and correctly classified zero of 39 negatives (run `a7e4b0fc`, source `dann-57893120`). These runs used different evaluation samples.
- **GU.** Two from-scratch DANN runs scored 66.07% and 79.03% balanced accuracy, with AUROC of 0.686 and 0.774, respectively. Each test split contained four speakers and had 42 or 32 utterances, respectively. The 79.03% result came from a split with one positive utterance (runs `dd85e309` and `3d00553b`).
- **Mini-conclusion.** ALC showed the clearest held-out classification signal. Balanced accuracy was near 50% in the listed SE-DAC218 runs, and the small GU test splits make its estimates sensitive to speaker assignment.

## Conclusions

- **Within-corpus result.** On ALC, both DANN configurations achieved about 74% balanced accuracy on the fixed held-out speaker split. The three-seed comparison showed a small average gain from speaker-adversarial training.
- **Generalization.** The logged ALC-to-SE-DAC218 direct-transfer run achieved 50.88% balanced accuracy. The fine-tuning example reached 0.614 AUROC on its own split, while its selected threshold labeled almost every utterance intoxicated. A matched target test split is needed to quantify the effect of fine-tuning.
- **Scope for the paper.** Frame these as utterance-level classification results. A stronger account of generalization would report performance over multiple speaker splits and uncertainty estimates that account for repeated utterances from the same speaker.
- **Mini-conclusion.** The reported results support speech-based condition classification on the held-out ALC split. Evidence for an adversarial benefit and for cross-corpus generalization is limited.
