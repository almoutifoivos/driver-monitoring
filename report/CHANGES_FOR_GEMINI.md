# Report changes after the four-head / two-crop update

These instructions are for editing the thesis in Google Docs. The architecture now uses **two crops (eyes + mouth)** and **four heads**. The old **face crop / face head** has been removed.

Use this document as a checklist. Do **not** change the D2 scores or the LLM scores unless a replacement is explicitly listed below.

---

## ⚠ Still present in the v9 PDF (verified)

The v9 PDF still contains these old Chapter 4 passages. They must be corrected before the report is consistent:

- §4.1.2: `CNN-V2` → `CNN`
- §4.1.2: `accuracy (0,886), macro-F1 (0,865) και balanced accuracy (0,842)` → `accuracy (0,852), macro-F1 (0,835) και balanced accuracy (0,834)`
- §4.1.2: `alert FAR (0,036)` → `alert FAR (0,109)`
- §4.1.2: `μηδενικό FPR υπνηλίας` → `FPR υπνηλίας 0,067`
- §4.1.2: `ανάκληση υπνηλίας (0,672)` → `ανάκληση υπνηλίας (0,721)`
- §4.1.2: `χάνει περίπου το ένα τρίτο` → `χάνει περίπου 28%`
- §4.1.2: `FPR 0% και precision 100%` → `FPR 6,7% και precision 75,9%`
- §4.1.2 and §4.2/§4.3/§4.4: all remaining `CNN-V2` → `CNN`
- §4.3: `22/22 και 0,65 s` → `22/22 και 0,59 s`
- §4.4: `20/21` (already alert at end) → `15/21`
- §4.4: `0,068 s` (yawn recovery median) → `0,134 s` (two occurrences)
- §4.6: `6,9×` → `5,4×`
- §4.6: `671 MB` → `648 MB`
- §4.6: `54,9 MB` → `44,7 MB`
- §4.6: `33×` → `43×`
- §4.6: check the D5 table itself: `84,8 ms`, `11,8/s`, `671 MB`, `54,9 MB`, `1.849 ms` → `66,4 ms`, `15,1/s`, `648 MB`, `44,7 MB`, `1.010 ms`

---

## 1. Global wording and names

Apply these throughout the report:

| Find | Replace with |
|---|---|
| `CNN-V2` (in Chapter 4 results text/tables) | `CNN` |
| `πεντακέφαλο pipeline` / `πέντε κεφαλές` / `five-head` | `τετρακέφαλο pipeline (eye+mouth)` / `τέσσερις κεφαλές` |
| `πέντε σημεία ελέγχου` / `πέντε checkpoints` | `τέσσερα σημεία ελέγχου` / `τέσσερα checkpoints` |
| `face state`, `face crop`, `κεφαλή προσώπου`, `περικοπή προσώπου` (when describing the **final** pipeline) | remove or replace with `eye + mouth crops` |
| `AI guarded`, `AI raw`, `ai_guarded`, `ai_raw` | `LLM 3B` / `LLM 7B` (if these names still appear anywhere) |

Important:

- The final model is **four heads over two crops**: eye state, mouth yawn, distraction eye, distraction mouth.
- Face detection still exists, but there is **no face classification crop/head**.
- In Chapter 4, the deployable method should be called **CNN**, not “CNN-V2” or “CNN four-head”.

---

## 2. Abstract

Find:

> με ακρίβεια **0,895** και macro-F1 **0,863** στο σύνολο ελέγχου

Replace with:

> με ακρίβεια **0,857** και macro-F1 **0,836** στο σύνολο ελέγχου

Also find:

> πολυκεφαλικό συνελικτικό δίκτυο MobileNetV4 με ξεχωριστές κεφαλές για κατάσταση προσώπου, μάτια και στόμα και με ξεχωριστό κλάδο διάσπασης

Replace with:

> πολυκεφαλικό συνελικτικό δίκτυο MobileNetV4 με ξεχωριστές κεφαλές για μάτια, στόμα και διάσπαση και με ξεχωριστό κλάδο διάσπασης

The D2 sentence (**65,5% accuracy / 63,9% macro-F1**) stays unchanged.

---

## 3. Chapter 1 — architecture summary

If the text says the final network has **five outputs**, change it to **four outputs**.

Remove the row for **“Κατάσταση προσώπου / face state”** from the head table. The final table should contain only:

| Κεφαλή | Είσοδος | Έξοδος |
|---|---|---|
| Κατάσταση ματιών | περικοπή ματιών | ανοιχτά / κλειστά |
| Κατάσταση στόματος | περικοπή στόματος | χασμουρητό / μη χασμουρητό |
| Απόσπαση – μάτια | περικοπή ματιών | `alert` / `distracted` |
| Απόσπαση – στόμα | περικοπή στόματος | `alert` / `distracted` |

Add or keep this sentence:

> Η βοηθητική κεφαλή ολόκληρου του προσώπου της πρώιμης V2 αφαιρέθηκε, επειδή δεν επηρέαζε την τελική απόφαση και η κλάση `distracted` της προερχόταν από άλλο dataset.

---

## 4. Chapter 3 — architecture and cost

### 4.1 Crops

If any passage says there are **three independent crops** or that the face crop feeds an auxiliary head, replace it with:

> χρησιμοποιεί **δύο ανεξάρτητες γεωμετρικά ορισμένες περικοπές**: των ματιών (και τα δύο μάτια μαζί με τα φρύδια) και του στόματος (χείλη, πηγούνι και βάση της μύτης). Μια τρίτη περικοπή ολόκληρου του προσώπου υπήρχε στην πρώιμη V2 ως βοηθητική legacy κεφαλή, αλλά αφαιρέθηκε από την τελική pipeline.

### 4.2 Eye threshold

If the text uses **0,60** as the closed-eye threshold, replace with **0,30**:

> `P_closed ≥ 0,30`

and add:

> Το κατώφλι 0,30 επιλέχθηκε μόνο στους validation συμμετέχοντες (`gA_5`, `gC_13`, `gZ_36`) για το καθαρό eye checkpoint· δεν βαθμονομήθηκε στο test set.

### 4.3 Cost table / text

Replace old values:

| Old | New |
|---|---|
| state path ≈42,9 ms | **≈37,6 ms** |
| full pipeline ≈11,8 fps / 84,8 ms | **≈15,1 fps / 66,4 ms** |
| five checkpoints ≈48 MB | **four checkpoints ≈44,7 MB** |
| peak memory ≈671 MB | **≈648 MB** |
| five backbones / five executions | **four backbones / four executions** |

---

## 5. Chapter 4 — D1 results

### 5.1 Table 4.1 — CNN row

Find the CNN row:

| Μέθοδος | Acc | Macro-F1 | Balanced Acc | Alert P | Alert FAR | Drowsy P | Drowsy R | Yawn P | Yawn R | Drowsy FPR | Yawn FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN-V2 | 0.886 | 0.865 | 0.842 | 0.864 | 0.036 | 1.000 | 0.672 | 0.870 | 0.889 | 0.000 | 0.027 |

Replace with:

| Μέθοδος | Acc | Macro-F1 | Balanced Acc | Alert P | Alert FAR | Drowsy P | Drowsy R | Yawn P | Yawn R | Drowsy FPR | Yawn FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN | 0.852 | 0.835 | 0.834 | 0.880 | 0.109 | 0.759 | 0.721 | 0.870 | 0.889 | 0.067 | 0.027 |

Do **not** change the EAR/MAR or LLM rows.

### 5.2 Table 4.2 — per-video CNN

Replace:

| Βίντεο | CNN |
|---|---:|
| `gB_9` | 0.891 / 0.834 |
| `gE_29` | 0.880 / 0.882 |

with:

| Βίντεο | CNN |
|---|---:|
| `gB_9` | **0.891 / 0.827** |
| `gE_29` | **0.817 / 0.833** |

### 5.3 Frame-level note

Find:

> **0.895 accuracy / 0.863 macro-F1**

Replace with:

> **0.857 accuracy / 0.836 macro-F1**

### 5.4 D1 interpretation paragraph

Update every occurrence of the old CNN numbers:

| Old | New |
|---|---|
| accuracy 0.886 | **0.852** |
| macro-F1 0.865 | **0.835** |
| balanced accuracy 0.842 | **0.834** |
| alert FAR 0.036 | **0.109** |
| drowsy precision 1.000 | **0.759** |
| drowsy recall 0.672 | **0.721** |
| drowsy FPR 0.000 | **0.067** |

The sentence:

> η per-driver EAR/MAR έχει υψηλότερη ανάκληση υπνηλίας (0.770 έναντι 0.672)

becomes:

> η per-driver EAR/MAR έχει υψηλότερη ανάκληση υπνηλίας (0.770 έναντι 0.721)

The sentence:

> πολύ κάτω από το CNN (0.886)

becomes:

> πολύ κάτω από το CNN (0.852)

### 5.5 D1 ranking

Replace:

> **CNN-V2 (0.865) > EAR/MAR per-driver (0.779) > EAR/MAR global (0.551) > LLM 7B (0.337) > LLM 3B (0.237)**

with:

> **CNN (0.835) > EAR/MAR per-driver (0.779) > EAR/MAR global (0.551) > LLM 7B (0.337) > LLM 3B (0.237)**

Replace:

> **CNN-V2 (0.886) > EAR/MAR per-driver (0.841) > ...**

with:

> **CNN (0.852) > EAR/MAR per-driver (0.841) > ...**

---

## 6. Chapter 4 — D2 results

D2 scores do **not** change.

Only rename the method:

> CNN-V2 → **CNN**

Current D2 scores for reference (keep as-is):

| Method | Acc | Macro-F1 | FPR |
|---|---:|---:|---:|
| CNN | 0.655 | 0.639 | 0.471 |
| LLM 7B | 0.588 | 0.478 | 0.846 |
| LLM 3B | 0.585 | 0.369 | 1.000 |
| EAR/MAR | 0.509 | 0.509 | 0.390 |

If the text says “the best of the three”, change to **“the best of the four”**.

Do **not** add AI guarded / AI raw.

---

## 7. Chapter 4 — D3 results

### 7.1 Latency sentence

Replace:

> 42,9 ms/frame για το state path του CNN, 84,8 ms για το πλήρες πεντακέφαλο pipeline

with:

> 37,6 ms/frame για το state path του CNN, 66,4 ms για το πλήρες τετρακέφαλο pipeline (eye+mouth)

### 7.2 Table 4.4 — CNN rows

Replace the drowsy CNN row:

> | Drowsy | CNN | 22 | 22/22 | 22/22 | 16/22 | 0.648 | 0.765 | 1.085 |

with:

> | Drowsy | CNN | 22 | 22/22 | 22/22 | **18/22** | **0.592** | **0.604** | **1.076** |

Replace the yawning CNN row:

> | Yawning | CNN | 8 | 8/8 | 8/8 | 8/8 | 0.379 | 0.392 | 0.443 |

with:

> | Yawning | CNN | 8 | 8/8 | 8/8 | 8/8 | **0.374** | **0.386** | **0.437** |

### 7.3 D3 interpretation

Replace:

> η CNN έχει 0.648 s, 16/22 εντός 1 s και P90 1.085 s

with:

> η CNN έχει **0.592 s, 18/22 εντός 1 s και P90 1.076 s**

Replace:

> η CNN (0.379 s)

with:

> η CNN (**0.374 s**)

---

## 8. Chapter 4 — D4 results

### 8.1 Table 4.5 — CNN rows

Replace:

> | Drowsy | CNN | 22 | 21 | 20 | 20 | 95.2% | 0.034 | 0.034 | 0.067 | 1 |

with:

> | Drowsy | CNN | 22 | 21 | **15** | 20 | 95.2% | 0.034 | **0.054** | **0.101** | 1 |

Replace:

> | Yawning | CNN | 8 | 7 | 3 | 7 | 100% | 0.068 | 0.101 | 0.195 | 0 |

with:

> | Yawning | CNN | 8 | 7 | **1** | 7 | 100% | **0.134** | **0.403** | **0.962** | 0 |

### 8.2 D4 interpretation

Replace:

> στα **20 από τα 21** ενεργά συμβάντα η CNN ήταν ήδη `ALERT`

with:

> στα **15 από τα 21** ενεργά συμβάντα η CNN ήταν ήδη `ALERT`

Replace:

> η CNN ακολουθεί (0.068 s)

with:

> η CNN ακολουθεί (**0.134 s**)

---

## 9. Chapter 4 — D5 results

### 9.1 Protocol paragraph

Replace:

> Το CNN είναι το **πλήρες πεντακέφαλο pipeline** (face state, eye state, mouth yawn, DMD distraction eye, DMD distraction mouth) ... **84,8 ms ανά επεξεργασμένη έξοδο, 11,8/s, peak RSS 671,3 MB** ... και τα πέντε checkpoints

with:

> Το CNN είναι το **πλήρες τετρακέφαλο pipeline eye+mouth** (eye state, mouth yawn, DMD distraction eye, DMD distraction mouth) ... **66,4 ms ανά επεξεργασμένη έξοδο, 15,1/s, peak RSS 647,8 MB** ... και τα τέσσερα checkpoints. Το face-state head έχει αφαιρεθεί.

Also replace the older diagnostic values:

> 42,9 ms / 23,3 fps / 590,9 MB

with:

> 37,6 ms / 589,1 MB

### 9.2 Table 4.6 — CNN row

Replace:

> | CNN-V2 (full five-head, stride 3) | 84,8 ms/processed frame | 11,8/s | 671 MB (CPU) | 54,9 MB | 521 ms | 1.849 ms |

with:

> | CNN (four-head eye+mouth, stride 3) | **66,4 ms/processed frame** | **15,1/s** | **648 MB (CPU)** | **44,7 MB** | **429 ms** | **1.010 ms** |

### 9.3 D5 interpretation

Replace every old value:

| Old | New |
|---|---|
| 6,9 φορές | **5,4 φορές** |
| 84,8 ms | **66,4 ms** |
| 11,8/s | **15,1/s** |
| 671 MB | **648 MB** |
| 54,9 MB | **44,7 MB** |
| 1,85 s setup | **1,01 s** |
| 33 φορές ταχύτερη από το 3B | **43 φορές** |
| 11,8 καταστάσεις/s | **15,1** |
| πεντακέφαλο pipeline | **τετρακέφαλο pipeline** |

Also change “πέντε δίκτυα” to “τέσσερα δίκτυα”.

---

## 10. Chapter 4 — Table 4.7 and summary

### 10.1 Table 4.7

Replace:

> D1: macro-F1 0.865, drowsy R 0.672, yawn R 0.889, drowsy FPR 0.095

with:

> D1: macro-F1 **0.835**, drowsy R **0.721**, yawn R 0.889, drowsy FPR **0.067**

Replace:

> CNN 22/22, 16/22 εντός 1 s, 0.648 s

with:

> CNN 22/22, **18/22** εντός 1 s, **0.592 s**

### 10.2 Chapter summary

Replace:

> macro-F1 0.865

with:

> macro-F1 **0.835**

Replace:

> CNN (22/22, 16/22 εντός 1 s)

with:

> CNN (22/22, **18/22** εντός 1 s)

Replace:

> CNN είναι συμβιβαστική (84.8 ms, 11.8/s, 671 MB CPU)

with:

> CNN είναι συμβιβαστική (**66.4 ms, 15.1/s, 648 MB CPU**)

---

## 11. Final consistency check

After editing, search the document for these old strings and make sure they are gone from the final results:

- `0,886`
- `0,865`
- `0,842` (when describing CNN accuracy)
- `0,672`
- `84,8`
- `11,8`
- `671`
- `54,9`
- `6,9`
- `16/22`
- `0,648`
- `1,085`
- `0,068`
- `πεντακέφαλο`
- `five-head`
- `CNN-V2` in Chapter 4
- `AI guarded`
- `AI raw`

Allowed remaining occurrences:

- `CNN-V2` is still acceptable in Chapter 3 as the architecture’s historical name if that is the intended naming, but Chapter 4 should use **CNN**.
- `πέντε` may remain for “πέντε διαστάσεις” (D1–D5), not for heads/crops.
- The LLM 3B drowsy recall is **0,721**, not 0,672. Do not keep 0,672 for the LLM.

The final model description should consistently be:

> **Four heads over two crops (eyes + mouth), no face classification head. Face detection is used only to locate the eye and mouth regions.**
