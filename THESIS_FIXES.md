# Thesis Fixes — Response to Three Review Points

## Do the points stand?

**1. Uneven theoretical depth and missing citations in the LLM section — yes, this stands.**

The MediaPipe, EAR/MAR/PnP and MobileNet sections are written at a different level from the LLM background. The LLM part currently reads like an introductory description: it explains *what* an LLM is, but it does not position the choices against the literature, does not cite the Qwen2.5 technical report or the SLM surveys, and does not discuss the trade-offs that justify 3B/7B local inference. This is a real weakness in an otherwise well-referenced chapter.

**2. Unexplained biological implausibility in the tuned thresholds — yes, this stands, and it is the most serious methodological issue of the three.**

A 0.20 s closure is approximately 6 frames at 29.76 fps. That is in the range of a normal blink, not a microsleep. A 0.20 s mouth opening is also far shorter than a typical yawn. The text presents these values as optimizer outputs without explaining that they sit at the lower edge of the search grid, that frame-level macro-F1 rewards sensitivity, and that short annotated segments or the five-frame grace window can make such values attractive. The practical consequence is a high false-alarm risk in a real vehicle. The thesis must state this explicitly and distinguish the tuned operating point from a physiological definition.

**3. Missing D2 binary prompt — yes, this stands for reproducibility.**

The thesis prints the four-class D1 prompt, but the distraction evaluation uses a different binary prompt (`ALERT` / `DISTRACTED`). Without showing or explicitly contrasting the two prompts, the reader cannot reproduce D2 or understand why the task framing changes.

Below are ready-to-paste fixes.

---

# Fix 1 — Revised LLM background with citations

The following can replace or be merged into the current 2.3.1–2.3.3. It keeps the technical level consistent with the rest of Chapter 2 and adds the missing citations.

## 2.3.1 Μεγάλα και μικρά γλωσσικά μοντέλα

Ως **γλωσσικό μοντέλο** (Language Model, LM) ορίζεται ένα μοντέλο που εκτιμά την πιθανότητα ακολουθιών tokens και, στην πράξη, την πιθανότητα του επόμενου token δεδομένου ενός context. Τα σύγχρονα **μεγάλα γλωσσικά μοντέλα** (Large Language Models, LLMs) βασίζονται σε αρχιτεκτονική **decoder-only Transformer** (Vaswani et al., 2017) και εκπαιδεύονται αυτοπαλινδρομικά σε μεγάλα σώματα κειμένου: δεδομένης μιας ακολουθίας εισόδου, προβλέπουν το επόμενο token και επαναλαμβάνουν τη διαδικασία μέχρι να ολοκληρωθεί η έξοδος (Brown et al., 2020· Zhao et al., 2023).

Η εκπαίδευση συνήθως διακρίνεται σε δύο στάδια. Στο πρώτο, η **προεκπαίδευση** (pretraining) σε μεγάλο όγκο δεδομένων καλλιεργεί τη γλωσσική ικανότητα και τη γενική γνώση. Στο δεύτερο, η **εκπαίδευση με επίβλεψη και η ευθυγράμμιση** (instruction tuning, preference optimization) προσαρμόζουν το μοντέλο ώστε να ακολουθεί οδηγίες, να απαντά σε συγκεκριμένη μορφή και να συμμορφώνεται με κανόνες ασφαλείας. Η κλιμάκωση των παραμέτρων, των δεδομένων και του υπολογισμού έχει μελετηθεί συστηματικά μέσω των **νόμων κλιμάκωσης** (Kaplan et al., 2020· Hoffmann et al., 2022), οι οποίοι εξηγούν γιατί τα μεγαλύτερα μοντέλα συνήθως γενικεύουν καλύτερα, αλλά με δυσανάλογο κόστος.

Ένα LLM δεν είναι προγραμματισμένο με ρητούς κανόνες· παράγει την έξοδο πιθανοτικά. Αυτό του επιτρέπει να γενικεύει σε νέες διατυπώσεις, αλλά εισάγει και γνωστούς περιορισμούς: **παραισθήσεις** (hallucinations), ευαισθησία στη διατύπωση του prompt, αστάθεια σε σύνθετες οδηγίες και αδυναμία εγγύησης ορθότητας. Γι' αυτό, σε κρίσιμα συστήματα, η έξοδος ενός LLM επικυρώνεται και δεν αποτελεί από μόνη της εγγύηση ασφάλειας.

### Από τα μεγάλα στα μικρά γλωσσικά μοντέλα

Στη βιβλιογραφία δεν υπάρχει ενιαίο, τυπικό όριο που να διαχωρίζει τα **μεγάλα** από τα **μικρά** γλωσσικά μοντέλα. Το όριο είναι συμβατικό και εξαρτάται από την εποχή, το διαθέσιμο hardware και το πεδίο εφαρμογής (Lu et al., 2024· Nguyen et al., 2024). Στην πράξη, ως **μικρά γλωσσικά μοντέλα** (Small Language Models, SLMs) χαρακτηρίζονται συνήθως μοντέλα μερικών εκατομμυρίων έως περίπου 10 δισεκατομμυρίων παραμέτρων, τα οποία μπορούν να εκτελεστούν σε καταναλωτική GPU, CPU ή συσκευή edge, συχνά με κβάντιση. Ως **μεγάλα** θεωρούνται μοντέλα δεκάδων ή εκατοντάδων δισεκατομμυρίων παραμέτρων, που απαιτούν data-center υποδομή. Η διάκριση είναι σχετική: ένα μοντέλο 7B είναι «μικρό» σε σχέση με ένα μοντέλο 70B, αλλά «μεγάλο» σε σχέση με ένα 1B (Chen et al., 2024).

Το μέγεθος σε παραμέτρους δεν είναι το μόνο κριτήριο. Σημασία έχουν επίσης:

- η ποσότητα και η ποιότητα των δεδομένων εκπαίδευσης,
- το μήκος του παραθύρου συμφραζομένων (context window),
- η αρχιτεκτονική και ο βαθμός ποσοτικοποίησης,
- η υπολογιστική ισχύς και η μνήμη που απαιτούνται,
- η καθυστέρηση και το κόστος ανά συμπερασμό,
- η ιδιωτικότητα και η δυνατότητα τοπικής εκτέλεσης.

Τα SLM δεν είναι απλώς «μικρότερα LLM». Είναι σχεδιασμένα για **τοπική εκτέλεση, χαμηλή καθυστέρηση, περιορισμένη μνήμη και προστασία δεδομένων**. Τα πλεονεκτήματά τους είναι η ανεξαρτησία από το δίκτυο, το προβλέψιμο κόστος, η ιδιωτικότητα και η δυνατότητα ενσωμάτωσης σε συστήματα όπου το cloud δεν είναι αποδεκτό. Τα μειονεκτήματά τους είναι η μικρότερη γενική γνώση, η ασθενέστερη συλλογιστική ικανότητα, η μεγαλύτερη ευαισθησία στο prompt και η συχνότερη αποτυχία σε σύνθετες ή μακροσκελείς οδηγίες (Lu et al., 2024· Nguyen et al., 2024).

### Η οικογένεια Qwen2.5

Η οικογένεια **Qwen2.5** (Qwen Team, 2024) περιλαμβάνει πυκνά, αποκωδικοποιητικά μοντέλα από **0,5 έως 72 δισεκατομμύρια παραμέτρους**, σε εκδόσεις base και instruction-tuned. Τα μοντέλα έχουν προεκπαιδευτεί σε έως 18 τρισεκατομμύρια tokens, υποστηρίζουν περισσότερες από 29 γλώσσες και παρουσιάζουν βελτιωμένη ικανότητα κατανόησης δομημένων δεδομένων, τήρησης οδηγιών και παραγωγής έγκυρου JSON (Qwen Team, 2024).

Αρχιτεκτονικά, τα Qwen2.5 ακολουθούν τη διάταξη decoder-only Transformer με **RoPE** για την κωδικοποίηση θέσης, **SwiGLU** ως μη γραμμικότητα, **RMSNorm** για κανονικοποίηση και **Grouped-Query Attention (GQA)** για μείωση της μνήμης του KV cache. Τα δύο μεγέθη που χρησιμοποιούνται στην εργασία συνοψίζονται στον παρακάτω πίνακα.

| Χαρακτηριστικό | Qwen2.5-3B | Qwen2.5-7B |
|---|---:|---:|
| Συνολικές παράμετροι | 3,09 δισ. | 7,61 δισ. |
| Επίπεδα | 36 | 28 |
| Κεφαλές προσοχής (Q / KV) | 16 / 2 | 28 / 4 |
| Μέγιστο context | 32.768 tokens | 131.072 tokens |
| Μέγιστη παραγωγή | 8.192 tokens | 8.192 tokens |
| Άδεια | Qwen Research | Apache 2.0 |

Και τα δύο μοντέλα διατίθενται ως instruction-tuned εκδόσεις, γεγονός που τα καθιστά κατάλληλα για οδηγίες συστήματος, δομημένη έξοδο και εργασίες ταξινόμησης. Η τοπική τους εκτέλεση γίνεται μέσω **Ollama** σε κβαντισμένη μορφή **GGUF**, η οποία μειώνει σημαντικά τις απαιτήσεις μνήμης και επιτρέπει την εκτέλεση σε καταναλωτικό hardware (Ollama, 2024· Gholami et al., 2022).

### Γιατί επιλέχθηκαν τα Qwen2.5-3B και Qwen2.5-7B

Η επιλογή δύο μεγεθών της ίδιας οικογένειας εξυπηρετεί έναν συγκεκριμένο μεθοδολογικό σκοπό: επιτρέπει να εξεταστεί κατά πόσον η συμπεριφορά του συστήματος οφείλεται στο **μέγεθος και τις δυνατότητες του μοντέλου** ή στους περιορισμούς της αναπαράστασης εισόδου και του prompt. Το 3B προσφέρει μικρότερο αποτύπωμα και ταχύτερη τοπική εκτέλεση, ενώ το 7B αυξάνει την ικανότητα συλλογισμού και το context, με μεγαλύτερο κόστος σε μνήμη και υπολογισμό. Και τα δύο ανήκουν στην κατηγορία των μικρών γλωσσικών μοντέλων με τη σημερινή έννοια, παρά το γεγονός ότι το 7B είναι σαφώς μεγαλύτερο από το 3B.

---

# Fix 2 — Physiological interpretation of the tuned thresholds

The following should be inserted after the threshold table in the rule-based section, or immediately after the discussion of grid-edge values.

## Φυσιολογική ερμηνεία των κατωφλιών

Τα κατώφλια του Πίνακα 3.x δεν πρέπει να ερμηνεύονται ως φυσιολογικοί ορισμοί μικρο-ύπνου ή χασμουρητού. Πρόκειται για **λειτουργικά σημεία λειτουργίας** (operating points) που προέκυψαν από αναζήτηση στο σύνολο ανάπτυξης με κριτήριο το frame-level macro-F1. Η διάκριση είναι ουσιαστική, επειδή η βελτιστοποίηση σε επίπεδο καρέ ευνοεί την ευαισθησία: μια σύντομη κλειστότητα ή ένα σύντομο άνοιγμα του στόματος αρκεί για να αλλάξει η ετικέτα σε ένα ή λίγα καρέ, ακόμη και αν το φαινόμενο δεν έχει φυσιολογική διάρκεια.

Η τιμή **0,20 s** αντιστοιχεί σε περίπου **6 καρέ** στα 29,76 fps. Αυτή η διάρκεια βρίσκεται στην κλίμακα ενός φυσιολογικού βλεφαρίσματος, όχι ενός μικρο-ύπνου. Στη βιβλιογραφία, ο μικρο-ύπνος συνήθως ορίζεται με διάρκεια από 0,5 s έως αρκετά δευτερόλεπτα, ανάλογα με το πεδίο και τον σκοπό της μέτρησης. Αντίστοιχα, ένα χασμουρητό διαρκεί τυπικά αρκετά δευτερόλεπτα· ένα άνοιγμα στόματος 0,20 s είναι πολύ πιθανότερο να είναι ομιλία, αναπνοή ή στιγμιαία κίνηση παρά χασμουρητό. Το παράθυρο χάριτος των πέντε καρέ (≈0,17 s) μειώνει περαιτέρω την πρακτική ελάχιστη διάρκεια και μπορεί να διατηρήσει ένα συμβάν ενεργό ακόμη και όταν το σήμα έχει επανέλθει για σύντομο διάστημα.

Η επιλογή των 0,20 s εξηγείται από τρεις παράγοντες:

1. **Περιορισμένο πλέγμα αναζήτησης.** Οι διάρκειες yawn και microsleep αναζητήθηκαν στο εύρος 0,20–0,80 s. Το 0,20 s είναι το κάτω άκρο· το γεγονός ότι ο optimizer το επέλεξε σημαίνει ότι η αντικειμενική συνάρτηση συνέχιζε να βελτιώνεται προς τα έξω, όχι ότι η τιμή είναι φυσιολογικά βέλτιστη.
2. **Frame-level βελτιστοποίηση.** Το macro-F1 σε επίπεδο καρέ επιβραβεύει την ανίχνευση σύντομων θετικών τμημάτων. Αν τα DMD annotations περιέχουν σύντομα ή ανομοιογενή τμήματα, ο optimizer προτιμά μικρότερες διάρκειες για να τα καλύψει.
3. **Ψευδείς συναγερμοί.** Σε πραγματικό όχημα, ένα κατώφλι 0,20 s θα μπορούσε να ενεργοποιήσει ειδοποίηση για φυσιολογικό βλεφάρισμα ή για σύντομη ομιλία. Αυτό είναι ακριβώς το είδος σφάλματος που η D1 μετρά ως alert false-alarm rate.

Γι' αυτό, τα κατώφλια αυτά είναι κατάλληλα για **σύγκριση μεθόδων κάτω από το ίδιο πρωτόκολλο**, όχι για απευθείας ανάπτυξη σε όχημα. Μια παραγωγική έκδοση θα απαιτούσε:

- ελάχιστη διάρκεια μικρο-ύπνου μεγαλύτερη από τη διάρκεια ενός βλεφαρίσματος (π.χ. ≥0,5 s ή ≥1,0 s),
- ελάχιστη διάρκεια χασμουρητού της τάξης των 1–2 s,
- χρονική εξομάλυνση που να μην επιτρέπει σε ένα μεμονωμένο καρέ να αλλάζει την κατάσταση,
- βαθμονόμηση ανά οδηγό για το EAR και το yaw,
- ρητό διαχωρισμό μεταξύ «ύποπτου συμβάντος» και «κρίσιμης ειδοποίησης».

Η ίδια η εργασία χρησιμοποιεί πιο συντηρητικό κατώφλι στη **σκληρή υπέρβαση** (μικρο-ύπνος ≥1,5 s), γεγονός που δείχνει ότι η διάκριση μεταξύ λειτουργικού κατωφλιού και κριτηρίου ασφαλείας είναι ήδη παρούσα στον σχεδιασμό. Αυτή η διάκριση πρέπει να δηλωθεί και στο κείμενο των κατωφλιών, όχι μόνο στην πολιτική ασφαλείας.

---

# Fix 3 — D2 binary prompt and prompt comparison

The following can be added after the four-class prompt, or in an appendix. It makes the D2 setup reproducible and explains why there are two prompts.

## 2.3.3.1 / 3.6.3.1 — Δυαδικό prompt διάσπασης (D2)

Για τη D2 δεν χρησιμοποιείται το τετραταξικό prompt της D1. Η διάσπαση είναι δυαδικό έργο (`ALERT` / `DISTRACTED`) και ένα τετραταξικό prompt θα τιμωρούσε το μοντέλο για μια σωστή απόφαση διατύπωσης. Χρησιμοποιείται το ακόλουθο system prompt:

```text
You are the Driver Distraction Agent in an automotive cockpit.
You do not see video or landmarks. You receive a window of geometric
measurements taken from the driver's face camera.

Signal definitions:
- yaw_deg: head yaw in degrees, deviation from the forward baseline. A
  sustained large absolute value means the head is turned away from the road.
- pitch_deg: head pitch in degrees.
- ear: eye aspect ratio; shrinks as the eyelids close.
- mar: mouth aspect ratio; grows as the mouth opens.
- window.face_frames: camera frames with a detectable face.

Each signal block reports mean, min, max, std, p10, p50, p90 and slope_per_s
over the window. `recent` shows the final seconds.

The task is binary. Choose exactly one state:
- ALERT: head near the forward direction, attentive to the road.
- DISTRACTED: sustained head turn away from the road.

No thresholds and no other system's verdict are provided. Decide for yourself
what counts as a sustained turn, using your own knowledge of driving attention.
Do not default to any state. Use only the numbers provided and never invent
sensor values. Return exactly one JSON object with `driver_state` and
`reasoning` (under 600 characters).
```

Το μήνυμα χρήστη είναι:

```text
Classify the driver as ALERT or DISTRACTED at the end of this window, using the measurements only.

{JSON όπως στην Ενότητα 3.6.2}

Return JSON with keys: driver_state, reasoning.
```

Η έξοδος περιορίζεται σε `driver_state ∈ {ALERT, DISTRACTED}` και `reasoning`. Η διαφορά από την D1 συνοψίζεται στον παρακάτω πίνακα.

| Στοιχείο | D1 — κατάσταση οδηγού | D2 — διάσπαση |
|---|---|---|
| Έργο | τετραταξική ταξινόμηση | δυαδική ταξινόμηση |
| Επιτρεπτές έξοδοι | `ALERT`, `DROWSY`, `YAWNING`, `DISTRACTED` | `ALERT`, `DISTRACTED` |
| Θετική κλάση | — | `DISTRACTED` |
| Prompt | τετραταξικό state prompt | δυαδικό distraction prompt |
| Είσοδος | παράθυρο 10 s | ίδιο παράθυρο + ουδέτερο yaw baseline συνεδρίας |
| Έξοδος | `driver_state`, `reasoning` | `driver_state`, `reasoning` |
| Βαθμολόγηση | 3 κλάσεις· το `DISTRACTED` προβάλλεται σε `ALERT` | δυαδική· FPR, recall, macro-F1 |

Η επιλογή του δυαδικού prompt είναι μεθοδολογικά αναγκαία: το D2 μετρά την ικανότητα διάκρισης `alert` / `distracted`, όχι την ικανότητα επιλογής ανάμεσα σε τέσσερις καταστάσεις. Χωρίς τον διαχωρισμό, η σύγκριση με το CNN και το EAR/MAR θα ήταν άνιση, επειδή οι δύο τελευταίες μέθοδοι παράγουν δυαδική έξοδο για τη διάσπαση.

---

# References to add

- Vaswani, A., et al. (2017). *Attention Is All You Need*. NeurIPS.
- Brown, T. B., et al. (2020). *Language Models are Few-Shot Learners*. NeurIPS.
- Kaplan, J., et al. (2020). *Scaling Laws for Neural Language Models*. arXiv:2001.08361.
- Hoffmann, J., et al. (2022). *Training Compute-Optimal Large Language Models*. arXiv:2203.15556.
- Zhao, W. X., et al. (2023). *A Survey of Large Language Models*. arXiv:2303.18223.
- Lu, Z., et al. (2024). *Small Language Models: Survey, Measurements, and Insights*. arXiv:2409.15790.
- Nguyen, C. V., et al. (2024). *A Survey of Small Language Models*. arXiv:2410.20011.
- Chen, Y., et al. (2024). *What is the Role of Small Models in the LLM Era: A Survey*. arXiv:2409.06857.
- Qwen Team (2024). *Qwen2.5 Technical Report*. arXiv:2412.15115.
- Qwen Team (2024). *Qwen2.5: A Party of Foundation Models*. Blog post.
- Gholami, A., et al. (2022). *A Survey of Quantization Methods for Efficient Neural Network Inference*. arXiv:2103.13630.
- Ollama (2024). *Ollama Documentation*.
- Gerganov, G. (2023). *llama.cpp: LLM inference in C/C++* (GGUF format).

---

# Where to insert

- **Fix 1:** replace or merge the current 2.3.1–2.3.3. Keep the Transformer formulas if they are already in 2.3.2; the new text supplies the citations and the SLM/Qwen positioning.
- **Fix 2:** insert after the threshold table in the rule-based section (the table with EAR, MAR, yawn, microsleep, PERCLOS).
- **Fix 3:** insert after the four-class prompt, or in an appendix with the full prompts. Add the comparison table to the LLM architecture section.
