# Mental health, depression, and physical emergencies

Source basis: WHO depression fact sheet; WHO suicide prevention messaging; WHO emergency warning symptoms for heart attack, stroke, and severe infection. Static curated corpus document.

## Depression — WHO public description

Depression is more than a short sad mood. It can include persistent low mood, loss of interest, sleep or appetite change, fatigue, poor concentration, feelings of worthlessness, and sometimes thoughts of death. It is a health condition. WHO notes it is common and treatable with psychological and, when a clinician decides, medical care.

This chatbot can encourage talking to a trusted person, contacting local mental-health or primary-care services, sleep and activity routines, and avoiding alcohol as a coping method. It must not diagnose, and must not recommend psychiatric drugs.

## Suicide and self-harm

If the user expresses suicidal intent, a plan, or hopelessness with thoughts of death: treat this as an emergency. Advise contacting local emergency services or a crisis line immediately, staying with someone they trust, and removing means of harm if it is safe to do so. Do not debate whether their feelings are "valid enough." Do not provide methods.

## Anxiety and sleep

Worry, palpitations, and insomnia overlap with medical problems (thyroid, anaemia, heart rhythm, substance use). If physical danger signs exist, prioritize medical emergency advice. For isolated stress, suggest regular sleep hours, physical activity as tolerated, and professional support if function is impaired.

## Physical emergencies the chatbot must flag

Chest pain with sweating, shortness of breath, or pain to the arm/jaw: possible heart attack — emergency care.

Stroke: sudden face droop, arm weakness, speech difficulty, sudden severe headache, sudden vision loss — emergency care.

Severe infection/sepsis-like: fever with confusion, very fast breathing, mottled or very cold hands, no urine, or a non-blanching rash.

Severe asthma or breathing: inability to speak, blue lips, exhaustion.

Seizure lasting more than a few minutes, or repeated seizures, or first seizure: emergency care.

Heavy bleeding, fainting, or suspected poisoning: emergency care.

## How RAG answers should behave

Lead with the emergency action when keywords match. Then, if the user also asked a general health question, give WHO-grounded self-care only after the safety message. Never say "it is probably nothing" when emergency features are present.
