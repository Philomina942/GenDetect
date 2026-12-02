# Day 22 – Custom CNN vs ResNet50 Comparison

## 1. Objective
To compare the performance of the custom CNN baseline and fine-tuned ResNet50 for AI-generated image detection using the saved evaluation metrics.

## 2. Experimental Results

| Metric | Custom CNN | ResNet50 |
|---|---:|---:|
| Accuracy | 93.86% | 97.51% |
| Precision | 93.71% | 98.18% |
| Recall | 94.02% | 96.81% |
| F1-score | 93.87% | 97.49% |
| ROC-AUC | Not available | 99.74% |

## 3. Confusion Matrix Analysis

| Error type | Custom CNN | ResNet50 |
|---|---:|---:|
| FAKE predicted REAL | 631 | 179 |
| REAL predicted FAKE | 598 | 319 |
| Total errors | 1,229 | 498 |

## 4. Key Findings

- ResNet50 achieved higher accuracy, precision, recall and F1-score than the custom CNN.
- ResNet50 reduced the total number of classification errors from 1,229 to 498.
- The fine-tuned ResNet50 demonstrated stronger classification performance in this evaluation.

## 5. Conclusion

The experimental results indicate that the fine-tuned ResNet50 outperformed the custom CNN baseline across all four directly comparable metrics. This supports the use of transfer learning for the GenDetect image classification task.

## 6. Limitations

- ROC-AUC was not available for the custom CNN.
- Identical test-image membership and preprocessing configurations must be verified before making a definitive direct-comparison claim.
- Results are specific to the evaluated datasets and experimental settings.

## 7. Saved Outputs

- `results/model_comparison/model_comparison_metrics.csv`
- `results/model_comparison/cnn_vs_resnet50_comparison.csv`
- `results/model_comparison/cnn_vs_resnet50_comparison.png`
- `results/model_comparison/figures/`
