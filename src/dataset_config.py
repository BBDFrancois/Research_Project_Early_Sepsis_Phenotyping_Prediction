"""Only metadata aliases. Signal lists use original CSV names and order."""

FILES = dict(physionet2019="Dataset.csv", mimic3="mimic3_wide_clean.csv", mimic4="mimic4_wide_clean.csv")
METADATA = {
    "physionet2019": dict(Patient_ID="Patient_ID", Hour="Hour", SepsisLabel="SepsisLabel"),
    "mimic3": dict(SUBJECT_ID="Patient_ID", ICUSTAY_ID="Stay_ID", hr="Hour",
                   SepsisLabel="SepsisLabel", charttime_floor="charttime_floor", t_sepsis="t_sepsis"),
    "mimic4": dict(subject_id="Patient_ID", stay_id="Stay_ID", hr="Hour",
                   SepsisLabel="SepsisLabel", onset_hr="onset_hr"),
}
STATIC_COLUMNS = {
    "physionet2019": {"Age": "Age", "Gender": "Gender"},
    "mimic3": {"age": "Age", "GENDER": "Gender"},
    "mimic4": {"age": "Age", "gender": "Gender"},
}

# Only measurements. Exclude treatments, outcomes, and derived scores.
# Exploratory: MIMIC-III hourly urineoutput includes default zeros and possible overcounts.
SIGNALS = {
    "physionet2019": """
        HR O2Sat Temp SBP MAP DBP Resp EtCO2 BaseExcess HCO3 FiO2 pH PaCO2 SaO2 AST BUN Alkalinephos
        Calcium Chloride Creatinine Bilirubin_direct Glucose Lactate Magnesium Phosphate Potassium
        Bilirubin_total TroponinI Hct Hgb PTT WBC Fibrinogen Platelets
    """.split(),
    "mimic3": """
        heartrate tempc sysbp diasbp meanbp resprate spo2 glucose etco2 gcs_motor gcs_verbal
        gcs_eyes gcs_total ph pco2 po2 fio2 aado2 baseexcess bicarbonate_bg totalco2 chloride_bg
        calcium_bg glucose_bg hematocrit_bg hemoglobin_bg so2 carboxyhemoglobin methemoglobin
        potassium_bg sodium_bg temperature_bg albumin aniongap bicarbonate bilirubin
        bilirubin_direct bilirubin_indirect bun calcium chloride creatinine glucose_lab hematocrit
        hemoglobin inr lactate magnesium phosphate platelet potassium ptt sodium wbc alt alp ast
        amylase ck_cpk ck_mb ggt ldh lipase fibrinogen pt d_dimer thrombin troponin_i troponin_t
        ntprobnp crp mch mchc mcv rbc rdw neutrophils_pct lymphocytes_pct monocytes_pct
        eosinophils_pct basophils_pct bands neutrophils_abs lymphocytes_abs monocytes_abs urineoutput icp
    """.split(),
    "mimic4": """
        heart_rate sbp dbp mbp sbp_ni dbp_ni mbp_ni resp_rate temperature spo2 glucose_vital icp
        gcs_motor gcs_verbal gcs_eyes gcs_total ph pco2 po2 so2 aado2 aado2_calc pao2fio2ratio
        pao2fio2ratio_art fio2 fio2_chartevents baseexcess lactate bicarbonate_bg totalco2_bg
        hematocrit_bg hemoglobin_bg carboxyhemoglobin methemoglobin calcium_ionized chloride_bg
        temperature_bg potassium_bg sodium_bg glucose_bg creatinine sodium potassium bicarbonate bun
        calcium_total chloride glucose_lab anion_gap albumin globulin total_protein platelet
        hemoglobin hematocrit wbc mch mchc mcv rbc rdw rdwsd alt alp ast amylase bilirubin_total
        bilirubin_direct bilirubin_indirect ck_cpk ck_mb ggt ldh d_dimer fibrinogen thrombin inr pt
        ptt wbc_diff neutrophils_pct neutrophils_abs lymphocytes_pct lymphocytes_abs monocytes_pct
        monocytes_abs eosinophils_pct eosinophils_abs basophils_pct basophils_abs bands
        immature_granulocytes atypical_lymphocytes metamyelocytes nrbc troponin_t ntprobnp crp urine_output
    """.split(),
}
