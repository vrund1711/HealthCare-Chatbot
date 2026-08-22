# Static WHO corpus (not user-uploaded)

This folder is the **fixed, curated knowledge base** for RAG.

Unlike a document-QA product that indexes files a user uploads at runtime
(for example DocuMind), these texts are:

- selected once by the project
- loaded once into the backend
- chunked, embedded with PubMedBERT, and stored in a FAISS flat index
- never replaced by patient-uploaded PDFs

Patient lab reports are **query context only**. They are not added to the
vector store.

Each markdown file is an original, structure-aware summary of publicly
available WHO guidance (fact sheets and guidelines). They are written for
retrieval (clear `##` sections) rather than as a verbatim copy of WHO PDFs.

| File | WHO topics used |
| --- | --- |
| `fever_influenza_respiratory.md` | Influenza, self-care for fever, when to seek care |
| `diarrhoea_ors.md` | Diarrhoeal disease, ORS, dehydration |
| `malaria_dengue.md` | Malaria, dengue |
| `tuberculosis.md` | Tuberculosis |
| `diabetes_blood_glucose.md` | Diabetes, diagnostic glucose/HbA1c criteria |
| `hypertension_cvd.md` | Hypertension, cardiovascular risk |
| `anaemia_nutrition.md` | Anaemia haemoglobin cut-offs, iron, diet |
| `lab_reference_who.md` | WHO-aligned lab interpretation notes |
| `covid19.md` | COVID-19 |
| `pregnancy_child_health.md` | Pregnancy warning signs, child health |
| `mental_health_emergencies.md` | Depression, suicide, emergency symptoms |
| `healthy_lifestyle.md` | Physical activity, diet, tobacco, alcohol |
| `kidney_liver_thyroid.md` | Kidney, hepatitis/liver, thyroid |
| `wash_antimicrobials.md` | WASH, hand hygiene, antimicrobial resistance |
