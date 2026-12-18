# Should Young Job Seekers Prioritize Large Employers When Starting Their Careers?

## Objective

I examined whether starting a career at a large establishment increases annual earnings five years later. The objective was to help young job seekers, parents, and career advisors evaluate the importance of establishment size when choosing a first full-time job.

## Methodology

- Analyzed data from the National Longitudinal Survey of Youth 1997 (NLSY97), focusing on individuals who entered their first observed adult full-time jobs between 1999 and 2005.
- Defined large establishments as those with at least 500 employees and measured annual earnings five years after career entry in 2010 USD.
- Constructed an analytical sample of 1,391 individuals, including 129 treated and 1,262 comparison observations.
- Applied Double Machine Learning (DML-IRM) to estimate the average treatment effect (ATE), using random forests and five-fold cross-fitting.
- Controlled for gender, race, entry age, ASVAB percentile, parental education, and entry year.
- Examined propensity score overlap and conducted a robustness check by restricting the sample to estimated propensity scores between 0.05 and 0.95.
- Conducted an OLS-based sensitivity analysis to assess vulnerability to unobserved confounding.
- Implemented and verified the reusable `src/analysis.py` module.
- Developed and deployed an interactive Streamlit dashboard with what-if scenarios and dynamically updated confidence intervals.

## Key Findings

- Workers who started at large establishments earned 1,984.05 USD more per year on average in the unadjusted comparison.
- The baseline DML estimate was 1,923.56 USD, with a 95% confidence interval of [-3,068.91, 6,916.02] USD and a p-value of 0.4502.
- Approximately 21.93% of observations had estimated propensity scores below 0.05, indicating limited overlap.
- After overlap trimming, the sample decreased to 1,086 individuals, and the estimated effect declined to 374.19 USD, with a 95% confidence interval of [-4,102.11, 4,850.49] USD.
- The OLS-based robustness value was 2.582%, suggesting potential vulnerability to unobserved confounding. This is a complementary sensitivity diagnostic rather than a direct sensitivity bound for DML.
- The Python module reproduced the original sample sizes, estimates, standard errors, confidence intervals, and sensitivity results.
- Both DML confidence intervals included zero and effects above the provisional 3,000 USD decision threshold.

I found that the available evidence is inconclusive regarding whether starting at a large establishment provides a meaningful earnings advantage. Young job seekers should therefore consider establishment size alongside actual compensation, training opportunities, job fit, and career prospects rather than prioritizing size alone.

## Limitations

- The causal interpretation relies on conditional independence and sufficient overlap.
- Unobserved education, ability, and career motivation may generate upward confounding bias.
- Overlap trimming changes the target population, so the difference between the estimates cannot be interpreted solely as evidence of bias.
- Missing establishment-size information and complete-case selection may introduce selection bias in either direction.
- The historical sample may not be representative of today's labor market.
- The provisional decision threshold of 3,000 USD was selected after examining the preliminary data.

## Interactive Dashboard

[Streamlit Dashboard](https://econ5200-career-earnings.streamlit.app/)

The dashboard allows users to adjust the minimum meaningful earnings advantage, select between the full and overlap-trimmed samples, and explore hypothetical bias scenarios. The estimated effect, confidence interval, and recommendation update according to the selected scenario.

The hypothetical bias adjustment is not an empirically estimated bias, and the average treatment effect should not be interpreted as an individual earnings prediction.

## Presentation

[Five-Minute Presentation Video](https://youtu.be/5xNnPhgsibw)

## Repository Structure

- `final_project.ipynb`: Full analysis and documentation
- `src/analysis.py`: Reusable data cleaning and estimation module
- `app.py`: Interactive Streamlit dashboard
- `results.json`: Estimated results and confidence intervals
- `requirements.txt`: Python dependencies

## Data Source

National Longitudinal Survey of Youth 1997 (NLSY97)

https://www.nlsinfo.org/

The analysis requires the following extracted files in the `data/` directory:

- `nlsy97_career_data.csv`
- `nlsy97_career_data.cdb`

## Reproduction

The analysis was conducted using Python 3.13.

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the analysis from the repository root to reproduce the statistical estimates and generate `results.json`:

```bash
python src/analysis.py --data-dir data --output results.json
```

Launch the dashboard locally:

```bash
streamlit run app.py
```
