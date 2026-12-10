# SVM: Gene Selection Experiment

## The question
Can the SVM predict immunotherapy response using only a few genes (top 5, 10 or 20) as well as, or better than, when it uses all the genes?

## What I did
1. **Data:** I used 27 pretreatment tumour samples from 26 patients (15 responders, 12 non-responders).
   - Pt16 was removed from the whole analysis because it was taken during treatment.
   - Responders (complete or partial response) were labelled 1, and non-responders (progressive disease) were labelled 0.
   - Gene expression values were converted with log2(FPKM + 1).

2. **Splits:** I used the team's shared splits file, so the SVM was tested on exactly the same splits as logistic regression and random forest.
   - The split is 5-fold cross-validation, repeated 10 times, which gives 50 train/test splits.
   - Pt27A and Pt27B are from the same patient, so they were always kept in the same fold.

3. **Gene selection:** In each split, genes were ranked with an ANOVA F-score using only the training samples.
   - The top 5, 10 or 20 genes were kept. The test samples were never used to choose genes.
   - I also ran the SVM with all genes (the current feature set) to compare.

4. **Model:** After choosing the genes, the data was scaled and a linear SVM was trained.
   - Scaling and training used the training samples only.
   - The SVM settings were the same for every gene setting (C = 1, balanced class weights).

5. **Benchmark:** A majority-class benchmark was also run on the same splits. It always guesses the most common class, so it shows what "no skill" looks like (50% balanced accuracy).

6. **Scoring:** For every split I recorded balanced accuracy, ROC-AUC, sensitivity and specificity.
   - I averaged the 5 folds in each repeat, then reported the mean and standard deviation across the 10 repeats.
   - Confusion matrices are aggregated across the 10 repeats: 27 samples × 10 repeats = 270 held-out predictions. These are not 270 different patients.

7. **Gene frequency:** For the top-10 setting, I counted how often each gene was selected across the 50 splits.

## Results
| SVM setting | Balanced accuracy (SD) | ROC-AUC |
|---|---|---|
| All genes | 0.50 (0.07) | 0.49 |
| Top 5 genes | 0.54 (0.12) | 0.57 |
| Top 10 genes | 0.49 (0.08) | 0.53 |
| Top 20 genes | 0.49 (0.06) | 0.52 |
| Majority benchmark | 0.50 | 0.50 |

The most frequently selected genes (top-10 setting) were MAP2K5 (76% of splits), ALDH1L2 (62%) and CDH1 (52%).

## Conclusion
- Using fewer genes did not clearly improve the SVM. All settings performed close to the 50% benchmark.
- The top-5 setting was slightly higher, but its variation was large, so the difference is not meaningful with only 27 samples.
- Frequently selected genes were chosen consistently by this method, but that does not make them confirmed biomarkers.
