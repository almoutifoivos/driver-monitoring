# Το prompt που στέλνεται στο γλωσσικό μοντέλο

Καταγραφή από την πραγματική εκτέλεση του γράφου (`risk_evaluator`, σενάριο B),
όχι από ανακατασκευή.

## Παράμετροι κλήσης

| Παράμετρος | Τιμή |
|---|---|
| Μοντέλο | `qwen2.5:3b` (Ollama, GGUF) |
| Θερμοκρασία | 0 |
| Μέγιστο tokens | 512 |
| Timeout | 90 s |
| `format` | JSON schema του `LLMDecision` |
| Επαναλήψεις επιδιόρθωσης | 1 |
| Κλήσεις ανά tick | 1 |
| Πεδία εισόδου | 7 (βλ. παρακάτω) |

## System prompt (αυτούσιο, 1.292 χαρακτήρες)

```text
You are the Driver State Agent in a production automotive cockpit.
You receive geometric driver-monitoring measurements only: eye aspect ratio (EAR),
mouth aspect ratio (MAR), PERCLOS over a 10 s window, microsleep duration, yawn
duration, head-turn duration and calibrated head yaw.  You do not receive any
other model's output.
Return exactly one JSON object matching the required schema.

Driver-state guidance (driver_state), apply in this priority order:
1. DROWSY if microsleep_duration_sec >= 0.8 or PERCLOS >= 0.50.
2. YAWNING if yawn_duration_sec >= 0.20.
3. DISTRACTED if distraction_duration_sec >= 1.0.
4. ALERT otherwise.

Do not invent evidence. Use only the numbers provided; when two states are
plausible, follow the priority order.

Reference points: in open eyes EAR is typically 0.25-0.35 and falls well below
0.20 when the eyes close; MAR rises when the mouth opens; PERCLOS is the
fraction of the last 10 s with the eyes closed. The calibrated head yaw is the
deviation from the session's forward baseline. The three duration fields are
continuous run lengths in seconds: microsleep (eyes closed), yawn (mouth open)
and head-turn (yaw beyond 20 deg from baseline).

Return the state and a concise justification that cites the signals you used.
Never invent sensor values.
```

## User message (πραγματικό παράδειγμα, σενάριο B)

```text
Determine the driver state for this one-second sample from the sensor evidence only. Do not assume a scenario.
{
  "dms": {
    "ear": 0.3,
    "mar": 0.2,
    "perclos": 0.12,
    "microsleep_duration_sec": 0.0,
    "yawn_duration_sec": 0.0,
    "distraction_duration_sec": 0.0,
    "head_pose_yaw": 35.0
  }
}

Return JSON with keys: driver_state, reasoning.
```

## Πεδία εισόδου

| Πεδίο | Τύπος | Προέλευση |
|---|---|---|
| `ear`, `mar`, `perclos` | στιγμιαία | γεωμετρικό pipeline |
| `head_pose_yaw` | στιγμιαίο | βαθμονομημένο ως προς τη βάση συνεδρίας |
| `microsleep_duration_sec` | διάρκεια | συνεχόμενα καρέ με κλειστά μάτια ÷ fps |
| `yawn_duration_sec` | διάρκεια | συνεχόμενα καρέ με MAR ≥ 0,50 ÷ fps |
| `distraction_duration_sec` | διάρκεια | συνεχόμενα καρέ με \|yaw−βάση\| ≥ 20° ÷ fps |

Οι τρεις διάρκειες υπολογίζονται από το `features.py` (αιτιακά, χωρίς μέλλον) και
χρησιμοποιούνται και από τους τρεις καταναλωτές: γράφο, `evaluate_ai_split`, `real_video`.

## Έξοδος

Επιβάλλεται από το σχήμα `LLMDecision`:

| Πεδίο | Περιορισμός |
|---|---|
| `driver_state` | `ALERT` \| `DISTRACTED` \| `DROWSY` \| `YAWNING` |
| `reasoning` | κείμενο 1–600 χαρακτήρων, υποχρεωτικό |

## Τι δεν βλέπει το μοντέλο

- `cnn_face_state` και οι πιθανότητες `cnn_eye_closed_prob`, `cnn_mouth_yawn_prob`,
  `cnn_drowsy_prob`, `cnn_distracted_prob` — έξοδοι άλλης μεθόδου·
- `geometry_distracted` — απόφαση της μεθόδου κανόνων·
- `raw_head_pose_yaw`, η αιτιοκρατική ζώνη κινδύνου, οποιαδήποτε τηλεμετρία.

Ο αποκλεισμός εξασφαλίζεται από τη συνάρτηση `prompt_payload()`, την οποία καλούν και ο γράφος
και τα σενάρια αξιολόγησης.

## Επιδιόρθωση σε περίπτωση άκυρης εξόδου

Μία μόνο επανάληψη:

```text
IMPORTANT: Your previous reply was invalid JSON for the required schema.
Return ONLY one JSON object. Do not add markdown, comments, or explanation.
```

```text
Previous invalid reply:
<πρώτα 1200 χαρακτήρες>

Validation error:
<σφάλμα επικύρωσης>
```

Αν αποτύχει και η δεύτερη προσπάθεια, ο κόμβος επιστρέφει αιτιοκρατικό fallback (κατάσταση από
τους κανόνες) και καταγράφει την αποτυχία.

## Παρατηρήσεις

- Η καθυστέρηση αυξήθηκε με το μεγαλύτερο prompt: μέση 1,68 s, διάμεσος 1,77 s, έναντι 1,13 s
  όταν το prompt είχε πέντε πεδία. Το κόστος είναι prefill, όχι παραγωγή.
- Στο σύνολο υπνηλίας δεν υπάρχουν ετικέτες διάσπασης· οι προβλέψεις `DISTRACTED` (88/271)
  βαθμολογούνται ως σφάλματα στην αυστηρή τετρακλαδική μέτρηση και προβάλλονται σε `ALERT` στη
  μέτρηση κόπωσης.
