# Laboratory report explanation using WHO-aligned ranges

Source basis: WHO diagnostic cut-offs for glucose and anaemia; WHO BMI classification; WHO blood pressure threshold; public WHO notes on hepatitis B/C testing. Static curated corpus. Patient-uploaded reports are query context only and are never indexed into FAISS.

## How to read any lab report

A lab report lists a test name, a result, units, and often a reference interval. "High" or "low" flags are relative to that laboratory's method. WHO population cut-offs (diabetes, anaemia, BMI, blood pressure) are additional public-health anchors this chatbot may cite.

Always: quote the patient's number and the printed reference range; state units; note that one abnormal value is not a full diagnosis; recommend clinician review; do not prescribe medicines.

## Complete blood count (CBC)

Haemoglobin: use WHO anaemia cut-offs in the anaemia document, plus the lab's range. White blood cell count (WBC): a high count can reflect infection or inflammation; a very low count needs prompt clinical advice, especially with fever. Platelets: very low platelets raise bleeding risk (dengue, other illnesses, marrow problems); very high counts also need clinical interpretation. This chatbot does not diagnose leukemia or infection type from a CBC.

## Glucose, HbA1c, and urine glucose

See the diabetes document for WHO fasting, OGTT, and HbA1c cut-offs. Fasting means no caloric intake for at least 8 hours for a fasting glucose test. Random glucose is interpreted with symptoms. Urine glucose is a crude marker and is not a WHO diagnostic criterion for diabetes.

## Kidney-related tests

Creatinine and estimated GFR are used by clinicians to assess kidney filtration. WHO highlights kidney disease as a consequence of diabetes and hypertension. A rising creatinine or falling eGFR compared with prior tests matters more than a single borderline value. Dehydration can temporarily raise creatinine. This chatbot does not stage chronic kidney disease as a formal diagnosis.

Electrolytes (sodium, potassium): very high or very low potassium is potentially dangerous (heart rhythm). Direct the user to urgent care if the report is marked critical or if there is weakness, palpitations, or confusion.

## Liver tests and viral hepatitis

ALT, AST, bilirubin, and ALP can rise in hepatitis, alcohol-related liver disease, medicines, gallstones, or other conditions. WHO recommends testing and treatment pathways for hepatitis B and C in clinical programmes. An isolated mild ALT rise is not a diagnosis. Jaundice (yellow eyes, dark urine) with fever or confusion needs prompt care. This chatbot does not interpret ultrasound reports as a radiologist would.

## Thyroid (TSH, free T4)

Thyroid-stimulating hormone (TSH) is the usual screening test. High TSH can suggest underactive thyroid; low TSH can suggest overactive thyroid, with exceptions (illness, pregnancy, medicines). WHO addresses iodine deficiency as a cause of thyroid disorders at population level. Individual treatment is clinical. Mention pregnancy as a reason for specialist interpretation.

## Lipids, uric acid, and vitamin D

Lipids: see hypertension/CVD document. Uric acid: high values associate with gout in some people but are not a WHO emergency threshold; severe joint pain with swelling needs a clinician. Vitamin D: many labs flag low 25-OH vitamin D; sun exposure, diet, and supplements are clinical decisions. Do not prescribe high-dose vitamin D.

## BMI and nutrition notes sometimes printed on reports

WHO adult BMI: underweight < 18.5; normal 18.5–24.9; overweight 25.0–29.9; obesity ≥ 30.0 kg/m². Some Asian populations may have higher cardiometabolic risk at lower BMI; a clinician individualizes this. BMI does not measure body fat directly.

## Safety rules for this RAG chatbot on lab reports

If values look critically abnormal (very low haemoglobin, very high glucose with symptoms, dangerously abnormal potassium, or the lab marked "critical"), tell the user to contact the reporting laboratory/clinic or emergency services the same day. Never add the uploaded report into the WHO vector index.
