# Data Card — GA 5800 Capstone EDA
**Student:** Meng Song

---

## Section 1 — Feature Dictionary (Analysis Sample, n = 14,905)

**Target:** `goal1_target` — bottom 10% academic performer in semester 2 (binary, 16.1% positive rate)  
**Prediction time:** End of semester 1, before semester 2 begins

| Feature | Semantic type | % missing | Univariate notes | Bivariate signal (stat, effect size) | MI score (rank/58) | Multicoll. flag | Leakage flag | Recommended treatment | Encoding | Scaling | Keep / Drop |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **GPA & Academic Performance** | | | | | | | | | | | |
| final_gpa | continuous | 0.0% | Mean=3.25, std=1.09; left-skewed; bimodal in low performers | r=-0.48, AUC=0.83 | 0.106 (1) | VIF=3.2 ok | None | Retain | — | StandardScaler | **Keep** |
| sem_gpa | continuous | 0.0% | Calculated from grades; nearly identical to final_gpa | r=-0.47, AUC=0.83 | 0.101 (3) | VIF=40 HIGH | None | Drop — subsumed by final_gpa | — | — | **Drop** |
| CUM_GPA | continuous | 0.0% | Equals sem_gpa for new students | r=-0.47, AUC=0.82 | 0.104 (2) | VIF=21 HIGH | None | Drop — subsumed by final_gpa | — | — | **Drop** |
| sem1_min_course_gpa | continuous | 0.0% | Worst course grade; r=0.86 with final_gpa | r=-0.43, AUC=0.81 | 0.089 (4) | VIF=22 HIGH (round 2) | None | Drop — r=0.86 with final_gpa; r=-0.91 with sem1_std | — | — | **Drop** |
| sem1_std_course_gpa | continuous | 0.2% | Within-student grade consistency; impute 0.2% | r=0.35, AUC=0.76 | 0.072 (5) | VIF=2.0 ok | None | Impute median | — | StandardScaler | **Keep** |
| sem1_max_course_gpa | continuous | 0.0% | Best course grade | r=-0.32, AUC=0.68 | 0.055 (8) | VIF=12 HIGH | None | Drop — subsumed by final_gpa + sem1_std | — | — | **Drop** |
| sem1_pct_failed | continuous | 0.0% | Pct courses failed; right-skewed; 84% = 0 | r=0.36, AUC=0.66 | 0.055 (6) | VIF=3.5 ok | None | Retain | — | StandardScaler | **Keep** |
| sem1_n_failed | count | 0.0% | Number of failed courses | r=0.35, AUC=0.66 | 0.052 (9) | VIF=16 HIGH | None | Drop — subsumed by sem1_pct_failed | — | — | **Drop** |
| sem1_has_repeat | binary | 0.0% | 8% positive rate; strong non-linear interaction | d=0.37 | 0.005 (42) | VIF=1.8 ok | None | Retain | Binary 0/1 | — | **Keep** |
| UNT_PASSD_PRGRSS | count | 0.0% | Credits passed this semester; discrete distribution | r=-0.36, AUC=0.72 | 0.055 (7) | VIF=8.6 moderate | None | Retain | — | StandardScaler | **Keep** |
| UNT_TAKEN_PRGRSS | count | 0.0% | Credits attempted this semester | r=-0.09, AUC=0.57 | 0.009 (40) | VIF=2.1 ok | None | Retain | — | StandardScaler | **Keep** |
| sem1_n_intro | count | 0.0% | Number of intro-level courses | r=-0.11, AUC=0.59 | 0.011 (36) | VIF ok | None | Retain | — | StandardScaler | **Keep** |
| sem1_pct_intro | continuous | 0.0% | Pct intro-level courses; tiny effect | r=0.03 | 0.011 (34) | VIF ok | None | Retain | — | StandardScaler | **Keep** |
| sem1_n_subjects | count | 0.0% | Number of distinct subjects | r=-0.18, AUC=0.63 | 0.018 (28) | VIF=2.1 ok | None | Retain | — | StandardScaler | **Keep** |
| **Course Load** | | | | | | | | | | | |
| total_credits | count | 0.0% | Total credits semester 1 | r=-0.23, AUC=0.65 | 0.027 (20) | VIF=4.9 ok | None | Retain | — | StandardScaler | **Keep** |
| n_courses | count | 0.0% | Number of courses | r=-0.21, AUC=0.65 | 0.028 (19) | VIF=3.0 ok | None | Retain | — | StandardScaler | **Keep** |
| sem1_n_courses | count | 0.0% | Identical to n_courses | r=-0.21, AUC=0.65 | 0.028 (23) | VIF=∞ PERFECT | None | Drop — identical to n_courses | — | — | **Drop** |
| **Pre-Enrollment** | | | | | | | | | | | |
| DFW_prediction | continuous | 56.2% | Pre-enrollment DFW risk score; right-skewed; MNAR compressed by imputation | r=0.38, AUC=0.77 | 0.030 (17) | VIF=1.6 ok | None — pre-enrollment score, available before sem 1 | Median impute + dfw_available flag | — | StandardScaler | **Keep** |
| READER_RATING | continuous | 17.9% | Integer 1–10; MAR | r=0.33, AUC=0.74 | 0.042 (10) | VIF=2.0 ok | None | Median impute | — | StandardScaler | **Keep** |
| SAT_TOTAL | continuous | 66.7% | MNAR (test-optional); strong monotonic gradient | r=-0.28, AUC=0.72 | 0.016 (29) | VIF=1.2 ok | None | Median impute + sat_submitted flag | — | StandardScaler | **Keep** |
| **Engineered Missingness Flags** | | | | | | | | | | | |
| sat_submitted | binary | 0.0% | 1 = submitted SAT; MNAR signal | d=0.10 | 0.001 (50) | VIF ok | None — derived from missingness pattern, not target | Retain | Binary 0/1 | — | **Keep** |
| dfw_available | binary | 0.0% | 1 = DFW score available | d=0.04 | 0.003 (55) | VIF ok | None | Retain | Binary 0/1 | — | **Keep** |
| camp_email_known | binary | 0.0% | 1 = campus email flag recorded; strongest MNAR signal | d=0.47 | 0.020 (28) | VIF ok | None — MNAR mechanism validated; not derived from target | Retain | Binary 0/1 | — | **Keep** |
| **Demographic** | | | | | | | | | | | |
| FGEN_FLAG | binary | 18.3% | Block-missing (students not in bio_dem); 35% first-gen | d=0.34 | 0.010 (37) | VIF ok | None | Mode impute | Binary 0/1 | — | **Keep** |
| IPED_ETHNICITY | nominal | 18.3% | Block-missing; 8 levels; equity-sensitive | V=0.18 | — (27) | VIF ok | None | Mode impute; rare group → Other | OrdinalEncoder | — | **Keep** |
| RESIDENCY_DESCRIPTION | nominal | 18.3% | Block-missing; 4 levels: In/Out/NE/Unverified | V=0.07 | — (43) | VIF ok | None | Mode impute | OrdinalEncoder | — | **Keep** |
| MAIL_STATE | geographic | 18.3% | Block-missing; 108 unique; CT dominant (69%) | V=0.11 | — (37) | VIF ok | None | Mode impute; group rare → CT/MA/NY/NJ/Other | OrdinalEncoder | — | **Keep** |
| MAIL_COUNTRY | geographic | 18.3% | Block-missing; 96.7% USA; quasi-constant | V=0.07 (not sig.) | — (44) | VIF ok | None | Not significant after BH correction | — | — | **Drop** |
| AGE | continuous | 18.3% | Block-missing; skew=2.03; trivial effect | r=-0.02 | — (49) | VIF ok | None | Trivial effect size; drop | — | — | **Drop** |
| **Contact Preference** | | | | | | | | | | | |
| CAMP_PREF_EMAIL_FLAG | binary | 28.6% | MNAR; 3 states (Y/N/missing); perm rank 1 | V=0.19 (missingness) | 0.033 (12) | VIF ok | None | Retain as 3-state feature | OrdinalEncoder (3 states) | — | **Keep** |
| MAIL_PREF_EMAIL_FLAG | binary | 19.3% | MAR; strong signal | V=0.32 | 0.032 (14) | VIF ok | None | Mode impute | Binary 0/1 | — | **Keep** |
| MAIL_PREF_PHONE_FLAG | binary | 27.5% | Not significant after BH correction | V=0.02 (not sig.) | — (50) | VIF ok | None | Not significant; drop | — | — | **Drop** |
| CELL_PREF_PHONE_FLAG | binary | 18.5% | Not significant after BH correction | V=0.02 (not sig.) | — (51) | VIF ok | None | Not significant; drop | — | — | **Drop** |
| **Admissions & Application** | | | | | | | | | | | |
| HONORS_STUDENT | binary | 25.9% | MAR; missingness itself significant (V=0.07) | V=0.07 | — (40) | VIF ok | None | Mode impute | Binary 0/1 | — | **Keep** |
| Is_High_School | binary | 4.8% | MAR; small effect | d=0.08 | 0.000 (54) | VIF ok | None | Mode impute | Binary 0/1 | — | **Keep** |
| TEST_SCORE_OPTIONAL_INDICATOR | binary | 6.0% | MAR; 3 states (Yes/No/None) | V=0.10 | — (39) | VIF ok | None | Mode impute | OrdinalEncoder | — | **Keep** |
| INTENDED_ACADEMIC_PROGRAM | nominal | 4.8% | MAR; 12 levels; not significant after BH | V=0.03 (not sig.) | — (48) | VIF ok | None | Not significant; drop | — | — | **Drop** |
| INTENDED_ACADEMIC_PLAN | nominal | 4.8% | MAR; 139 unique; medium effect | V=0.13 | — (34) | VIF ok | None | Mode impute; rare → top 25 + Other | OrdinalEncoder | — | **Keep** |
| Current_Program | nominal | 4.8% | MAR; 13 levels; actual college at enrollment | V=0.23 | — (18) | VIF ok | None | Mode impute; rare → top 12 + Other | OrdinalEncoder | — | **Keep** |
| Current_Plan | nominal | 4.8% | MAR; 168 unique; actual major at enrollment | V=0.27 | 0.036 (11) | VIF ok | None | Mode impute; rare → top 20 + Other | OrdinalEncoder | — | **Keep** |
| INTENDED_CAMPUS | nominal | 4.8% | MAR; 5 levels; small effect | V=0.07 | — (45) | VIF ok | None | Mode impute | OrdinalEncoder | — | **Keep** |
| ADMITED_CAMPUS | nominal | 4.8% | MAR; 6 levels; medium effect | V=0.18 | — (29) | VIF ok | None | Mode impute | OrdinalEncoder | — | **Keep** |
| gpa_source | nominal | 0.0% | official vs calculated; no signal | V=0.00 | — (55) | VIF ok | None | No signal; drop | — | — | **Drop** |
| term_type | nominal | 0.0% | Fall/Spring/Summer/Winter; no signal | V=0.01 (not sig.) | — (52) | VIF ok | None | No signal; drop | — | — | **Drop** |
| cohort_type | nominal | 0.0% | Entry term type; no signal | V=0.01 (not sig.) | — (53) | VIF ok | None | No signal; drop | — | — | **Drop** |
| **Academic Standing** | | | | | | | | | | | |
| PLAN_DESCRIPTION | nominal | 0.0% | Actual major in sem 1; 252 unique | V=0.20 | — (24) | VIF ok | None — end of sem 1 data | Rare → top 20 + Other | OrdinalEncoder | — | **Keep** |
| PROGRAM_DESCRIPTION | nominal | 0.0% | Actual college in sem 1; 12 levels | V=0.16 | — (33) | VIF ok | None | Retain | OrdinalEncoder | — | **Keep** |
| PROGRAM_CAMPUS_DESCRIPTION | nominal | 0.0% | Campus in sem 1; 5 levels | V=0.19 | — (26) | VIF ok | None | Retain | OrdinalEncoder | — | **Keep** |
| PROGRAM_ACTION_DESCRIPTION | nominal | 0.0% | Matriculation action; 13 levels | V=0.07 | — (42) | VIF ok | None | Retain | OrdinalEncoder | — | **Keep** |
| **Behavioral (Model C — Fall 2023+)** | | | | | | | | | | | |
| tap_n_total | count | 0.0%* | Right-skewed; 27% students have 0 taps | r=-0.23, AUC=0.69 | 0.032 (15) | VIF=3.2 ok | None | Fill 0 for non-users; log1p | — | StandardScaler | **Keep** |
| tap_n_dining | count | 0.0%* | Highly correlated with tap_n_total | r=-0.22, AUC=0.68 | 0.033 (13) | VIF=1535 HIGH | None | Drop — subsumed by tap_n_total | — | — | **Drop** |
| tap_n_retail | count | 0.0%* | Correlated with tap_n_total | r=-0.17, AUC=0.66 | 0.026 (21) | VIF=89 HIGH | None | Drop — subsumed by tap_n_total | — | — | **Drop** |
| tap_total_spend | continuous | 0.0%* | Scales with tap count | r=-0.20, AUC=0.67 | 0.031 (16) | VIF=12 HIGH | None | Drop — subsumed by tap_n_total | — | — | **Drop** |
| tap_mean_spend | continuous | 0.0%* | Not significant | r=-0.01 (not sig.) | 0.022 (26) | VIF ok | None | Not significant; drop | — | — | **Drop** |
| tap_n_locations | count | 0.0%* | Campus location diversity | r=-0.23, AUC=0.68 | 0.030 (18) | VIF=3.2 ok | None | Fill 0 for non-users | — | StandardScaler | **Keep** |
| tap_pct_dining | continuous | 0.0%* | Pct dining vs retail taps | r=-0.16, AUC=0.59 | — (32) | VIF=2.0 ok | None | Fill 0 for non-users | — | StandardScaler | **Keep** |
| rec_n_visits | count | 0.0%* | Right-skewed; 29.5% students have 0 visits | r=-0.16, AUC=0.67 | — (31) | VIF=1.5 ok | None | Fill 0 for non-users; log1p | — | StandardScaler | **Keep** |
| rec_n_programs | count | 0.0%* | Structured class attendance | r=-0.12, AUC=0.60 | — (35) | VIF=1.2 ok | None | Fill 0 for non-users | — | StandardScaler | **Keep** |

*Behavioral missingness filled with 0 (non-use ≠ true missing). 27.3% of Model C students have no tap data; 29.5% have no rec data.

**Summary:** 58 candidate features → 37 Keep, 21 Drop (14 VIF, 5 not significant, 2 trivial effect)

---

## Section 2 — Full Column Schema (All 7 Source Tables)

| Table | Feature | Semantic type | % missing | Univariate notes | Bivariate signal | MI | Multicoll. flag | Leakage flag | Recommended treatment | Encoding | Scaling | Keep / Drop |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **academic_standing** | | | | | | | | | | | | |
| academic_standing | STDNT_CAR_NBR | nominal | 0.0% | Quasi-constant 99.8% = 0 | — | — | — | None | Drop — quasi-constant | — | — | **Drop** |
| academic_standing | STRM | nominal | 0.0% | Term code identifier | — | — | — | None | Drop — identifier | — | — | **Drop** |
| academic_standing | STRM_DESCRIPTION | nominal | 0.0% | Human-readable term label | — | — | — | None | Drop — metadata | — | — | **Drop** |
| academic_standing | PROGRAM_DESCRIPTION | nominal | 0.0% | College/school; 12 unique values | V=0.16 | — (33) | ok | None | Rare → Other | OrdinalEncoder | — | **Keep** |
| academic_standing | PROGRAM_STATUS_DESCRIPTION | nominal | 0.0% | Active/Discontinued/Dismissed; 7 levels | — | — | — | Leakage-suspect — post-enrollment status | Drop — leakage risk | — | — | **Drop** |
| academic_standing | PROGRAM_ADMIT_TERM_DESCRIPTION | nominal | 0.0% | Admission term | — | — | — | None | Drop — redundant with cohort_strm | — | — | **Drop** |
| academic_standing | PROGRAM_EXPECTED_GRADUATION_TERM_DESCRIPTION | nominal | 17.0% | Not yet assigned for active students | — | — | — | None | Drop — irrelevant for first-year | — | — | **Drop** |
| academic_standing | PROGRAM_DEGREE_CHECKOUT_STATUS_DESCRIPTION | nominal | 88.9% | Only populated at graduation | — | — | — | None | Drop — 89% missing, irrelevant | — | — | **Drop** |
| academic_standing | PROGRAM_COMPLETION_TERM_DESCRIPTION | nominal | 94.0% | Only populated at graduation | — | — | — | None | Drop — 94% missing, irrelevant | — | — | **Drop** |
| academic_standing | PROGRAM_CAMPUS_DESCRIPTION | nominal | 0.0% | Campus; 5 levels; Storrs 80.6% | V=0.19 | — (26) | ok | None | Retain | OrdinalEncoder | — | **Keep** |
| academic_standing | PROGRAM_ACTION_DESCRIPTION | nominal | 0.0% | Matriculation action; 13 levels | V=0.07 | — (42) | ok | None | Retain | OrdinalEncoder | — | **Keep** |
| academic_standing | PROGRAM_ACTION_DATE | datetime | 0.0% | Date of action | — | — | — | None | Drop — metadata | — | — | **Drop** |
| academic_standing | PLAN_DESCRIPTION | nominal | 0.0% | Actual major; 252 unique | V=0.20 | — (24) | ok | None | Rare → top 20 + Other | OrdinalEncoder | — | **Keep** |
| academic_standing | ACADEMIC_SUB_PLAN_DESCRIPTION | nominal | 82.2% | Concentration; 176 unique; mostly null | — | — | — | None | Drop — 82% missing in population; 100% in Model C | — | — | **Drop** |
| academic_standing | ACAD_LEVEL_BOT_DESC | ordinal | 0.0% | First Year/Sophomore/Junior/Senior; constant for first-year analysis | — | — | — | None | Drop — constant = First Year in model sample | — | — | **Drop** |
| academic_standing | UNT_TAKEN_PRGRSS | count | 0.0% | Credits attempted; coerce object → int64 | r=-0.09 | — (40) | ok | None | Retain | — | StandardScaler | **Keep** |
| academic_standing | UNT_PASSD_PRGRSS | count | 0.0% | Credits passed; coerce object → int64 | r=-0.36, AUC=0.72 | 0.055 (7) | VIF=8.6 moderate | None | Retain | — | StandardScaler | **Keep** |
| academic_standing | TOT_TAKEN_PRGRSS | count | 0.0% | Cumulative credits attempted | — | — | — | None | Drop — redundant with UNT_TAKEN for first-year | — | — | **Drop** |
| academic_standing | TOT_PASSD_PRGRSS | count | 0.0% | Cumulative credits passed | — | — | — | None | Drop — redundant with UNT_PASSD for first-year | — | — | **Drop** |
| academic_standing | TOT_CUMULATIVE | count | 0.0% | Cumulative total credits | — | — | — | None | Drop — redundant | — | — | **Drop** |
| academic_standing | CUM_GPA | continuous | 0.0% | Equals sem_gpa for new students; coerce object → float64 | r=-0.47, AUC=0.82 | 0.104 (2) | VIF=21 HIGH | None | Drop — subsumed by final_gpa | — | — | **Drop** |
| academic_standing | CUR_GPA | continuous | 0.0% | Same as sem_gpa via official source; 1 value > 4.0 | r=-0.47 | — | HIGH | None | Drop — redundant with final_gpa | — | — | **Drop** |
| academic_standing | ACAD_STANDING_ACTION_DESC | ordinal | 80.4% | 100% missing in Model C sample | — | — | — | None | Drop — 100% missing in analysis sample | — | — | **Drop** |
| academic_standing | ACAD_STANDING_ACTION_TERM_DESCRIPTION | nominal | 80.4% | Metadata | — | — | — | None | Drop — metadata | — | — | **Drop** |
| **application_details** | | | | | | | | | | | | |
| application_details | LAST_SCHOOL | nominal | 0.7% | 5,720 unique values; high cardinality | — | — | — | None | Drop — too high cardinality | — | — | **Drop** |
| application_details | APPLICATION_STATUS | nominal | 0.0% | All enrolled; no variance | — | — | — | None | Drop — constant in analysis sample | — | — | **Drop** |
| application_details | INTENDED_ACADEMIC_PROGRAM | nominal | 0.0% | 12 levels; not significant after BH | V=0.03 (not sig.) | — (48) | ok | None | Drop — not significant | — | — | **Drop** |
| application_details | Current_Program | nominal | 4.8% | 13 levels; actual college | V=0.23 | — (18) | ok | None | Mode impute; rare → Other | OrdinalEncoder | — | **Keep** |
| application_details | INTENDED_ACADEMIC_PLAN | nominal | 0.0% | 139 unique; intended major | V=0.13 | — (34) | ok | None | Rare → top 25 + Other | OrdinalEncoder | — | **Keep** |
| application_details | Current_Plan | nominal | 4.8% | 168 unique; actual major | V=0.27 | 0.036 (11) | ok | None | Mode impute; rare → top 20 + Other | OrdinalEncoder | — | **Keep** |
| application_details | INTENDED_CAMPUS | nominal | 0.0% | 5 levels; 88% Storrs | V=0.07 | — (45) | ok | None | Retain | OrdinalEncoder | — | **Keep** |
| application_details | ADMITED_CAMPUS | nominal | 3.6% | 6 levels | V=0.18 | — (29) | ok | None | Mode impute | OrdinalEncoder | — | **Keep** |
| application_details | NOTIFICATION_PLAN | nominal | 0.0% | Quasi-constant 97.8% Regular | — | — | — | None | Drop — quasi-constant | — | — | **Drop** |
| application_details | ADMITED_TERM | nominal | 0.0% | Term code; stored as int64 → cast to object | — | — | — | None | Drop — redundant with cohort_strm | — | — | **Drop** |
| application_details | HONORS_STUDENT | binary | 25.9% | MAR; missingness associated with target | V=0.07 | — (40) | ok | None | Mode impute | Binary 0/1 | — | **Keep** |
| application_details | SAT_TOTAL | continuous | 63.5% | MNAR (test-optional); monotonic gradient | r=-0.28, AUC=0.72 | 0.016 (29) | ok | None | Median impute + sat_submitted flag | — | StandardScaler | **Keep** |
| application_details | APPLIED_2nd_ACADEMIC_PROGRAM | nominal | 21.3% | Second choice; low signal | — | — | — | None | Drop — second choice, low signal | — | — | **Drop** |
| application_details | INTENDED_2nd_ACADEMIC_PROGRAM | nominal | 21.3% | Second choice; low signal | — | — | — | None | Drop — second choice, low signal | — | — | **Drop** |
| application_details | INTENDED_2nd_ACADEMIC_PLAN | nominal | 21.5% | Second choice; low signal | — | — | — | None | Drop — second choice, low signal | — | — | **Drop** |
| application_details | INTENDED_2nd_CAMPUS | nominal | 27.1% | Second choice; low signal | — | — | — | None | Drop — second choice, low signal | — | — | **Drop** |
| application_details | APPLIED_2nd_CAMPUS | nominal | 27.1% | Second choice; low signal | — | — | — | None | Drop — second choice, low signal | — | — | **Drop** |
| application_details | APPLIED_2nd_ACADEMIC_PLAN | nominal | 21.5% | Second choice; low signal | — | — | — | None | Drop — second choice, low signal | — | — | **Drop** |
| application_details | Is_High_School | binary | 0.0% | 78% high school, 22% transfer | d=0.08 | 0.000 (54) | ok | None | Retain | Binary 0/1 | — | **Keep** |
| application_details | SUBMITTED_DATE | datetime | 2.8% | Application submission date | — | — | — | None | Drop — metadata | — | — | **Drop** |
| application_details | INTEREST_IN_SPECIAL_PROGRAM | binary | 95.9% | Quasi-constant 95.9% None | — | — | — | None | Drop — quasi-constant | — | — | **Drop** |
| application_details | READER_RATING | continuous | 20.2% | Integer 1–10; MAR | r=0.33, AUC=0.74 | 0.042 (10) | ok | None | Median impute | — | StandardScaler | **Keep** |
| application_details | TEST_SCORE_OPTIONAL_INDICATOR | binary | 6.0% | 3 states (Yes/No/None) | V=0.10 | — (39) | ok | None | Mode impute | OrdinalEncoder | — | **Keep** |
| **bio_dem** | | | | | | | | | | | | |
| bio_dem | FERPA | nominal | 0.0% | Quasi-constant 99.99% N | — | — | — | None | Drop — quasi-constant | — | — | **Drop** |
| bio_dem | AGE | continuous | 0.0% | Skew=2.03; log transform applied; trivial effect on target | r=-0.02 | — (49) | ok | None | Drop — trivial effect | — | — | **Drop** |
| bio_dem | MAIL_CITY | geographic | 0.0% | 2,817 unique; high cardinality; whitespace/non-ASCII | — | — | — | None | Drop — too high cardinality | — | — | **Drop** |
| bio_dem | MAIL_STATE | geographic | 0.0% | 108 unique; CT 69%; whitespace fake nulls | V=0.11 | — (37) | ok | None | Group rare → CT/MA/NY/NJ/Other | OrdinalEncoder | — | **Keep** |
| bio_dem | MAIL_POSTAL | geographic | 0.0% | 23,705 unique; high cardinality | — | — | — | None | Drop — too high cardinality | — | — | **Drop** |
| bio_dem | MAIL_COUNTRY | geographic | 0.0% | 73 unique; 96.7% USA; quasi-constant | V=0.07 (not sig.) | — (44) | ok | None | Drop — not significant | — | — | **Drop** |
| bio_dem | MAIL_COUNTRY_DESC_LONG | geographic | 0.0% | Redundant with MAIL_COUNTRY | — | — | — | None | Drop — redundant | — | — | **Drop** |
| bio_dem | MAIL_PREF_EMAIL_FLAG | binary | 0.9% | MAR; strong signal | V=0.32 | 0.032 (14) | ok | None | Mode impute | Binary 0/1 | — | **Keep** |
| bio_dem | MAIL_PREF_PHONE_FLAG | binary | 8.2% | MAR; not significant after BH | V=0.02 (not sig.) | — (50) | ok | None | Drop — not significant | — | — | **Drop** |
| bio_dem | CAMP_PREF_EMAIL_FLAG | binary | 25.6% | MNAR; 3 states; missingness V=0.190 | V=0.19; perm rank 1 | 0.033 (12) | ok | None | Retain as 3-state feature | OrdinalEncoder (3 states) | — | **Keep** |
| bio_dem | CELL_PREF_PHONE_FLAG | binary | 0.3% | Not significant after BH | V=0.02 (not sig.) | — (51) | ok | None | Drop — not significant | — | — | **Drop** |
| bio_dem | RESIDENCY_DESCRIPTION | nominal | 0.0% | 4 levels: In/Out/NE/Unverified; block-missing in 18.3% of analysis sample | V=0.07 | — (43) | ok | None | Mode impute | OrdinalEncoder | — | **Keep** |
| bio_dem | ATHLETIC_PARTICIPANT | binary | 98.0% | Quasi-constant 98% None | — | — | — | None | Drop — quasi-constant | — | — | **Drop** |
| bio_dem | INTERNATIONAL_INDICATOR | binary | 93.2% | 93.8% missing in Model C; redundant with MAIL_COUNTRY | — | — | — | None | Drop — 94% missing; redundant | — | — | **Drop** |
| bio_dem | FGEN_FLAG | binary | 0.0% | 35% first-gen; block-missing 18.3% in analysis | d=0.34 | 0.010 (37) | ok | None | Mode impute | Binary 0/1 | — | **Keep** |
| bio_dem | COHORT | nominal | 0.0% | Constant = UGFR | — | — | — | None | Drop — constant | — | — | **Drop** |
| bio_dem | IPED_ETHNICITY | nominal | 0.0% | 8 levels; equity-sensitive; block-missing 18.3% in analysis | V=0.18 | — (27) | ok | None | Mode impute; rare → Other | OrdinalEncoder | — | **Keep** |
| **dfw_predictions** | | | | | | | | | | | | |
| dfw_predictions | DFW_prediction | continuous | 0.0% | Pre-enrollment risk score 0–1; right-skewed; 56.2% missing in analysis (older cohorts) | r=0.38, AUC=0.77 | 0.030 (17) | ok | None — available before enrollment | Median impute + dfw_available flag | — | StandardScaler | **Keep** |
| dfw_predictions | DFW_flag | binary | 0.0% | Binary threshold of DFW_prediction | — | — | — | **Leakage-suspect** — binary restatement of DFW_prediction; no independent info | Drop — excluded per leakage screen | — | — | **Drop** |
| **grades_enrollment** | | | | | | | | | | | | |
| grades_enrollment | FERPA | nominal | 0.0% | Quasi-constant 99.98% N | — | — | — | None | Drop — quasi-constant | — | — | **Drop** |
| grades_enrollment | ACAD_CAREER | nominal | 0.0% | Constant = UGRD | — | — | — | None | Drop — constant | — | — | **Drop** |
| grades_enrollment | INSTITUTION | nominal | 0.0% | Constant = UCONN | — | — | — | None | Drop — constant | — | — | **Drop** |
| grades_enrollment | STRM | nominal | 0.0% | Term code identifier | — | — | — | None | Drop — identifier | — | — | **Drop** |
| grades_enrollment | CLASS_NBR | nominal | 0.0% | Course section identifier | — | — | — | None | Drop — identifier | — | — | **Drop** |
| grades_enrollment | STDNT_ENRL_STATUS | nominal | 0.0% | E/D/W; used in ETL filter | — | — | — | None | Drop — used in preprocessing only | — | — | **Drop** |
| grades_enrollment | GRADING_BASIS_ENRL | nominal | 0.0% | GRD/PNP/HON etc.; 14 levels | — | — | — | None | Drop — used in preprocessing only | — | — | **Drop** |
| grades_enrollment | GRADING_BASIS_DT | datetime | 0.0% | Date; metadata | — | — | — | None | Drop — metadata | — | — | **Drop** |
| grades_enrollment | OVRD_GRADING_BASIS | binary | 0.0% | Quasi-constant 98.2% N | — | — | — | None | Drop — quasi-constant | — | — | **Drop** |
| grades_enrollment | CRSE_GRADE_OFF | ordinal | 32.8% | Letter grade; whitespace = fake null; used to compute aggregates | — | — | — | None | Drop — aggregated into sem1 features | — | — | **Drop** |
| grades_enrollment | GRADE_DT | datetime | 32.8% | Grade posting date; metadata | — | — | — | None | Drop — metadata | — | — | **Drop** |
| grades_enrollment | REPEAT_CODE | nominal | 0.0% | Repeat indicator; whitespace = fake null 98.8% | — | — | — | None | Drop — aggregated into sem1_has_repeat | — | — | **Drop** |
| grades_enrollment | EARN_CREDIT | binary | 0.0% | Quasi-constant 95.4% Y | — | — | — | None | Drop — quasi-constant | — | — | **Drop** |
| grades_enrollment | UNT_TAKEN | count | 0.0% | Credits per course; used to compute totals | — | — | — | None | Drop — aggregated into total_credits | — | — | **Drop** |
| grades_enrollment | GRADE_POINTS | continuous | 0.0% | Grade points; used to compute GPA | — | — | — | None | Drop — aggregated into final_gpa | — | — | **Drop** |
| grades_enrollment | CRSE_ID | nominal | 0.4% | Course identifier | — | — | — | None | Drop — identifier | — | — | **Drop** |
| grades_enrollment | SESSION_CODE | nominal | 0.4% | Quasi-constant 95.6% = 1 | — | — | — | None | Drop — quasi-constant | — | — | **Drop** |
| grades_enrollment | CLASS_SECTION | nominal | 0.4% | Section code; metadata | — | — | — | None | Drop — metadata | — | — | **Drop** |
| grades_enrollment | SUBJECT | nominal | 0.4% | Academic department; 119 unique; used to compute sem1_n_subjects | — | — | — | None | Drop — aggregated into sem1_n_subjects | — | — | **Drop** |
| grades_enrollment | CATALOG_NBR | nominal | 0.4% | Course number; 1,912 unique; used to detect intro courses | — | — | — | None | Drop — aggregated into sem1_n_intro | — | — | **Drop** |
| grades_enrollment | INSTRUCTOR_EMPLID | identifier | 25.2% | Instructor ID; metadata | — | — | — | None | Drop — metadata | — | — | **Drop** |
| grades_enrollment | INSTRUCTOR_NAME | text | 25.2% | Instructor name; metadata | — | — | — | None | Drop — metadata | — | — | **Drop** |
| **one_card_taps** | | | | | | | | | | | | |
| one_card_taps | datetime | datetime | 0.0% | Tap timestamp; Jan 2023 – Dec 2025 | — | — | — | None | Drop — aggregated into tap features | — | — | **Drop** |
| one_card_taps | location | nominal | 0.07% | 101 unique dining/retail locations | — | — | — | None | Drop — aggregated into tap_n_locations | — | — | **Drop** |
| one_card_taps | plan | nominal | 0.0% | Meal plan type; 46 unique | — | — | — | None | Drop — aggregated at student level | — | — | **Drop** |
| one_card_taps | amount | continuous | 0.0% | Transaction amount; 151 negative (refunds); highly skewed | — | — | — | None | Drop — aggregated into tap_total_spend (itself dropped) | — | — | **Drop** |
| one_card_taps | operation | nominal | 0.07% | Dining/Retail-Owned/Retail-Partner; 4 levels | — | — | — | None | Drop — aggregated into tap_pct_dining | — | — | **Drop** |
| **rec_center_access** | | | | | | | | | | | | |
| rec_center_access | datetime | datetime | 0.0% | Entry timestamp; Jan 2023 – Dec 2025 | — | — | — | None | Drop — aggregated into rec_n_visits | — | — | **Drop** |
| rec_center_access | program | nominal | 94.4% | Structured class; null = building entry; 80 unique | — | — | — | None | Drop — aggregated into rec_n_programs | — | — | **Drop** |

*Note: grades_enrollment, one_card_taps, and rec_center_access columns are raw event-level data. All modeling features derived from these tables are aggregated at the student × semester level and documented in Section 1.*


