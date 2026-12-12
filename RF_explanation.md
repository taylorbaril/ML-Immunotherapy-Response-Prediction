# Random Forest: Gene Selection Experiment

## The question
Can the random forest predict immunotherapy response using only a few genes (top 5, 10 or 20) as well as, or better than, when it uses all the genes?

## Answers to the three points from the supervisor
- **Pt16:** Pt16 is removed from the whole analysis, not only from the training sets. It was the only on-treatment sample. It is not in `sample_info` after filtering or in `shared_cv_splits.csv`, so it never appears in a training or test fold. The notebook checks this with `assert "Pt16" not in X.index`.
- **Response labels:** Responder (complete or partial response) = 1 and non-responder (progressive disease) = 0. The same labels are used for logistic regression, SVM and random forest. Responder (1) is the positive class for every metric: sensitivity = responders correctly found, specificity = non-responders correctly found, and ROC-AUC uses the predicted probability of class 1.
- **Input features:** "Single gene expression data" means individual gene expression values, one column per gene. It does not mean one gene. The FPKM file has 25,268 genes. Before cross-validation we only apply log2(FPKM + 1). The current feature set is all genes that vary in the training fold, about 22,500 per fold, because genes that are constant in the training fold are dropped inside the pipeline. No gene was chosen by hand or with the full dataset.

## What I did
1. **Data:** I used 27 pretreatment tumour samples from 26 patients (15 responders, 12 non-responders).
   - Pt16 was removed from the whole analysis because it was taken during treatment.
   - Responders (complete or partial response) were labelled 1, and non-responders (progressive disease) were labelled 0.
   - Gene expression values were converted with log2(FPKM + 1).

2. **Splits:** I used the team's shared splits file (`shared_cv_splits.csv`), so the random forest was tested on exactly the same splits as logistic regression and the SVM.
   - The split is 5-fold cross-validation repeated 10 times, which gives 50 train/test splits.
   - Each repeat used a different shuffle (`StratifiedGroupKFold` with `random_state = 42 + repeat number`). The splits were saved once to the CSV, and all three models read that same file.
   - Pt27A and Pt27B are from the same patient, so they were always kept in the same fold.

3. **Gene selection:** In each split, genes were ranked with an ANOVA F-score using only the training samples (`SelectKBest(f_classif)` inside the pipeline).
   - The top 5, 10 or 20 genes were kept. The test samples were never used to choose genes.
   - I also ran the random forest with all genes (the current feature set) for comparison.

4. **Model:** After the genes were chosen, a random forest was trained on the training samples only.
   - The settings were the same for every gene setting: 200 trees, max depth 3, min 2 samples per leaf, balanced class weights, random_state 42.
   - No scaling was used. Trees split on thresholds, so scaling does not change the result. The email says to scale for LR and SVM only.

5. **Benchmark:** A majority-class benchmark was run on the same splits. It always predicts the most common class in the training fold, which shows what "no skill" looks like (50% balanced accuracy).

6. **Scoring:** For every split I recorded balanced accuracy, ROC-AUC (from predicted probabilities), sensitivity and specificity.
   - I averaged the 5 folds in each repeat, then reported the mean and standard deviation across the 10 repeats (pandas `std`, ddof = 1).
   - Confusion matrices are aggregated across the 10 repeats. They contain 270 repeated held-out predictions from 27 pretreatment samples representing 26 patients. These are not 270 independent observations.

7. **Gene frequency:** For the top-10 setting, I counted how often each gene was selected across the 50 splits. Each repeat-and-fold counts once. The selected genes are identical to the SVM run (the notebook checks this), because both runs use the same splits and the same ranking method.

## Results
| Random forest setting | Balanced accuracy (SD) | ROC-AUC |
|---|---|---|
| All genes (~22,500) | 0.52 (0.08) | 0.52 |
| Top 5 genes | 0.48 (0.07) | 0.49 |
| Top 10 genes | 0.48 (0.05) | 0.50 |
| Top 20 genes | 0.48 (0.09) | 0.48 |
| Majority benchmark | 0.50 | 0.50 |

The SD is the spread of the 10 repeat-level averages.

The most frequently selected genes in the top-10 setting were MAP2K5 (76% of splits), ALDH1L2 (62%) and CDH1 (52%).

## Three frequently selected genes (Step 6)
*Published evidence is kept separate from what our dataset shows.*

**MAP2K5 (MEK5), NCBI Gene ID 5607**
- **Function:** MEK5 is a kinase in the MEK5–ERK5 MAP kinase pathway, and ERK5 is its only known target.
- **Published findings:** Lab studies show that ERK5 is expressed and active in human melanoma. Blocking MEK5 or ERK5 slowed melanoma growth in cells and mice. One review reports that ERK5 pathway genes are amplified or over-expressed in about half of melanomas. These studies are about tumour growth and targeted drugs. I did not find a clear link to immunotherapy response.
- **In our data:** Mean log2 expression was slightly higher in responders (3.75) than in non-responders (3.03).
- Sources: https://www.ncbi.nlm.nih.gov/gene/5607 · https://pmc.ncbi.nlm.nih.gov/articles/PMC5945581 · https://pmc.ncbi.nlm.nih.gov/articles/PMC9315226

**ALDH1L2, NCBI Gene ID 160428**
- **Function:** ALDH1L2 is a mitochondrial enzyme in folate (one-carbon) metabolism that produces NADPH, which protects cells from oxidative stress.
- **Published findings:** In mice, melanoma cells that spread through the body relied on NADPH-producing folate enzymes, and knocking down ALDH1L2 reduced distant metastasis. I did not find a strong peer-reviewed link to anti-PD-1 response, so that connection is unconfirmed.
- **In our data:** Mean log2 expression was higher in non-responders (2.15) than in responders (0.88).
- Sources: https://www.ncbi.nlm.nih.gov/gene/160428 · https://pmc.ncbi.nlm.nih.gov/articles/PMC4644103

**CDH1 (E-cadherin), NCBI Gene ID 999**
- **Function:** CDH1 makes E-cadherin, a cell-to-cell adhesion protein. Its loss is a sign of mesenchymal (invasive) change.
- **Published findings:** This gene has the most direct link to our question. The study that produced GSE78220 (Hugo et al., *Cell* 2016) reported higher CDH1 in tumours that responded to anti-PD-1. A follow-up mouse study found that E-cadherin helps CD103+ immune cells attack melanoma, and that losing it reduced the response to checkpoint blockade.
- **In our data:** Mean log2 expression was clearly higher in responders (5.32) than in non-responders (1.85), the same direction as the published work. Because the published finding came from this same dataset, this is not independent confirmation.
- Sources: https://www.ncbi.nlm.nih.gov/gene/999 · https://pmc.ncbi.nlm.nih.gov/articles/PMC6420873 · https://doi.org/10.1016/j.cell.2016.02.065

## Conclusion
- **Fewer genes did not help the random forest.** Every setting was close to the 50% benchmark. The top 5, 10 and 20 settings (~0.48) were slightly below the all-genes setting (0.52), but the SDs overlap, so with 27 samples this difference should not be treated as real.
- **Gene selection was only partly stable.** A few genes were picked often (MAP2K5 in 76% of splits). However, 177 different genes were picked at least once in the top-10 setting, so the selected set changes a lot between folds.
- **Frequent selection is not proof of a biomarker.** It only means this procedure picked the gene consistently. CDH1 matches published work, but that work used the same patients.
- **Limitations:** We have only 27 samples from 26 patients. The fold-level results vary a lot. The 270 predictions are repeats of the same samples. We have no independent test dataset, and any improvement would need to be confirmed on one. All planned comparisons are reported above, not only the best one.
