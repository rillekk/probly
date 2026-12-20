# Entwicklungsprozess: probly_segbench

Dieses Dokument erklärt, **wie** das Benchmark-Framework entstanden ist, **welche Entscheidungen** dabei getroffen
wurden und **warum**, und welche **Konzepte** man kennen muss, um Code und Ergebnisse zu verstehen. Die technische
Referenz (englisch) steht in [README.md](README.md), [architecture.md](architecture.md), [metrics.md](metrics.md),
[extending.md](extending.md) und [limitations.md](limitations.md).

Grundlage war die Spezifikation `Claude Code SEP.txt`: ein modulares Benchmark-Framework für unsicherheitsbewusste
panoptische Segmentierung in der Robotik, aufbauend auf probly.

---

## 1. Ablauf in Phasen

| Phase | Inhalt | Ergebnis |
|---|---|---|
| 0. Analyse | Spezifikation gelesen, probly-APIs untersucht (`transformation.dropout`, `representer.Sampler`, `quantification`, `metrics`, `evaluation`), Checkpoints und HF-Modellcode inspiziert | Machbarkeit geklärt, offene Fragen an dich |
| 1. Rückfragen | Methode 2, Downloads, Cityscapes, Zielrechner | siehe Abschnitt 2 |
| 2. Datenverträge | `structures.py`, `values.py`: ein Format für Bilder, Ground Truth und Vorhersagen | Alle Komponenten sprechen dieselbe Sprache |
| 3. Evaluation zuerst | PQ-Matching und Unsicherheitsmetriken vor den Modellen | Metriken sind unabhängig von Modellen testbar |
| 4. Datensätze | synthetischer Datensatz (deterministisch), Cityscapes-Adapter | Tests ohne Downloads möglich |
| 5. Modelle | gemeinsame Basis `MaskClassificationAdapter`, dann Mask2Former, OneFormer, Toy-Modell | echte Modelle auf Demobild geprüft |
| 6. Methoden | `native` (Baseline) und `mc_dropout` (probly) | Varianz, Reproduzierbarkeit, Unverändertheit geprüft |
| 7. Engine, Konfiguration, Ergebnisse, Bericht, CLI | Orchestrierung ohne modellspezifische Sonderfälle | Demo läuft Ende-zu-Ende in ~20 s |
| 8. Tests, Lint, Typprüfung | 75 Tests (davon 6 mit echten Modellen), `prek` sauber | |
| 9. Dokumentation | englische Projektdoku + dieses Dokument | |

Die Reihenfolge "Evaluation vor Modellen" war bewusst: Wenn die Metrik falsch ist, sind alle späteren Zahlen wertlos.
Deshalb wurde das PQ-Matching als Erstes gebaut und gegen den offiziellen Code abgeglichen.

---

## 2. Entscheidungen, die du getroffen hast

| Frage | Deine Entscheidung | Folge im Code |
|---|---|---|
| Welche zweite Methode? | "Initial MC Dropout als Test, später alle probly-Methoden." | Nur `native` und `mc_dropout` implementiert, aber die Methodenschnittstelle hat vier Phasen (`check_compatibility`, `prepare`, `predict`, `cleanup`), damit Kalibrierung, Ensembles, Fine-Tuning-Methoden usw. später ohne Umbau passen ([extending.md](extending.md)). |
| Wo läuft der Benchmark? | Auf einem PC mit starker GPU; hier geht es um das Repository. | `device: auto`, GPU-Speichermessung, Smoke-Config mit reduzierter Auflösung für CPU-Tests. |
| Downloads? | "Lade alles Nötige." | Beide Checkpoints (Mask2Former ~0,5 GB, OneFormer ~2,6 GB) und das OneFormer-Demobild heruntergeladen und damit getestet. |
| Cityscapes? | Nicht verfügbar. | Adapter vollständig implementiert und mit einem künstlichen Verzeichnisbaum getestet; der echte Benchmark ist als **blockiert** markiert. Kein automatischer Download (Cityscapes braucht ein Konto). |

---

## 3. Zentrale Konzepte

### 3.1 Panoptische Segmentierung

Jedes Pixel bekommt **eine Klasse** und, bei zählbaren Objekten ("things": Auto, Person, ...), **eine Instanz**.
Hintergrundklassen ("stuff": Straße, Himmel, ...) haben genau ein Segment pro Bild. Im Code ist das eine
`segment_map` (H, W) `int32` mit Segment-IDs plus eine Liste von Segmentinfos (Kategorie, thing/stuff, Fläche,
Konfidenz). `0` heißt void/unzugeordnet.

### 3.2 Die vier ID-Räume (häufige Fehlerquelle)

| ID-Raum | Beispiel | Wo |
|---|---|---|
| Cityscapes **label id** | `26` = car | Rohannotation (`instanceIds.png`) |
| Cityscapes **trainId** = **Benchmark-Kategorie** | `13` = car | Ground Truth, Vorhersagen, Metriken |
| **Modell-Klassenindex** | Index in `config.id2label` | nur innerhalb des Adapters |
| **Segment-ID** | beliebig pro Bild | `segment_map` |

Modellklassen werden **über den Namen** auf Benchmark-Kategorien abgebildet (`bind_categories`). Für OneFormer wurde
geprüft, dass die Klassenreihenfolge der Checkpoint-Konfiguration stimmt; die Metadaten-JSON im Demo-Repository hat
eine andere Reihenfolge und wäre falsch gewesen. Ein Test prüft das ("road" muss unten im Bild liegen).

### 3.3 Mask-Classification-Modelle (Mask2Former, OneFormer)

Diese Modelle sagen nicht pro Pixel eine Klasse voraus, sondern **Q Queries** (100 bzw. 250), jede mit
* Klassenlogits `(K+1)` (K = 19 Klassen + "kein Objekt"),
* einer Maske `(H/4, W/4)`.

Die panoptische Karte entsteht erst in der Nachverarbeitung (Original-Algorithmus von Mask2Former): Queries mit
Score > 0,8 behalten, jedes Pixel der Query mit höchstem `Score * Maskenwahrscheinlichkeit` zuweisen, Segmente
verwerfen, die weniger als 80 % ihrer eigenen Maske behalten, Stuff-Queries derselben Klasse verschmelzen.

**Segmentkonfidenz (native Baseline):** der Score der Query; bei verschmolzenen Stuff-Segmenten der
pixelgewichtete Mittelwert der Scores.

### 3.4 Encode/Decode-Split mit Feature-Caching

Das Modell wird im Adapter in **encode** (Backbone + Pixel-Decoder, teuer, deterministisch) und **decode**
(Transformer-Decoder + Köpfe, hier wirkt Dropout) zerlegt. MC Dropout rechnet `encode` einmal und `decode` S-mal.
Geprüft: encode + decode liefert exakt dasselbe wie der normale HF-Forward-Pass. Ergebnis: 10 MC-Samples kosten
nur etwa das 2- bis 2,5-fache der nativen Laufzeit statt des 11-fachen.

### 3.5 MC Dropout mit probly

1. **prepare:** `probly.transformation.dropout(decoder, p)` erzeugt eine **Kopie** des Decoders, in der vor jedem
   `nn.Linear` (außer dem ersten) ein `nn.Dropout(p)` steht. Das Originalmodell bleibt unverändert.
   *Problem:* `nn.MultiheadAttention` greift direkt auf `out_proj.weight` zu; wenn probly `out_proj` in ein
   `Sequential` verpackt, stürzt es ab. *Lösung:* `probly_dropout_shielded` ersetzt Attention-Module vor der
   Transformation kurz durch Platzhalter und setzt sie danach wieder ein.
2. **Strategie `auto`:** Mask2Former wurde **ohne** Dropout trainiert (`dropout = 0.0`), also wird Dropout eingefügt
   (`insert`). OneFormer hat **trainierte** Dropout-Schichten (p = 0,1), also werden diese verwendet (`existing`).
   Trainiertes Dropout ist das methodisch sauberere MC Dropout.
3. **predict:** erst ein deterministischer Durchlauf (dessen Maske wird bewertet), dann zieht
   `probly.representer.Sampler` S Decoder-Durchläufe; probly schaltet dabei **nur** die Dropout-Schichten in den
   Trainingsmodus.
4. Jeder Durchlauf wird in eine **pixelweise Klassenverteilung** `(h, w, K)` umgerechnet. Warum dieser Umweg? Query-
   und Segment-IDs sind zwischen Durchläufen nicht stabil (Query 17 kann im nächsten Durchlauf ein anderes Objekt
   sein), man kann sie also nicht mitteln. Pixel sind dagegen stabil.
5. probly berechnet pro Pixel:
   * **totale Unsicherheit** `H(mittleres p)` (`entropy_of_expected_predictive_distribution`),
   * **aleatorisch** `mittel(H(p_s))` (`conditional_entropy`),
   * **epistemisch** = Differenz = **Mutual Information** (`mutual_information`).
6. Mittelwerte über die Pixel jedes Segments ergeben die Segmentwerte.

**Wichtig:** MC Dropout ändert hier die **Maske nicht**, PQ ist deshalb identisch zur Baseline. Verglichen werden nur
die Unsicherheitswerte. So bleibt der Effekt der Unsicherheitsmethode isoliert.

### 3.6 Was ist "richtig" und "falsch"? (offizielles PQ-Matching)

Ein vorhergesagtes Segment ist **TP**, wenn es mit einem Ground-Truth-Segment derselben Klasse IoU > 0,5 hat (void-
Pixel zählen nicht zur Vereinigung). Sonst ist es **FP**, außer es liegt zu mehr als 50 % auf void oder auf einer
Crowd-Region seiner Klasse, dann wird es ignoriert. Nicht gefundene Ground-Truth-Segmente sind **FN**.

Die Implementierung wurde an 30 zufälligen Bildern gegen `pq_compute_single_core` aus `cityscapesscripts` geprüft:
identische TP/FP/FN, IoU-Summen und PQ/SQ/RQ.

### 3.7 Unsicherheitsevaluation

Die Einheit ist das **vorhergesagte Segment**, das Ziel ist "TP (richtig) oder FP (falsch)".

| Frage | Metrik | Gut ist |
|---|---|---|
| Stimmt die Konfidenz als Wahrscheinlichkeit? | Brier, ECE, NLL, Reliability-Diagramm | niedrig |
| Markiert hohe Unsicherheit die falschen Segmente? | Error-AUROC, Error-AUPRC (Fehler = positive Klasse) | hoch (AUROC 0,5 = Zufall) |
| Sinkt die Fehlerrate, wenn man die unsichersten Segmente verwirft? | Risk-Coverage-Kurve, AURC, Excess-AURC | niedrig |
| Erkennt die Unsicherheit fremde Bilder? | OOD-AUROC, AUPR, FPR\@95 (nur mit OOD-Labels) | hoch / niedrig |

Wo möglich werden probly-Funktionen verwendet (`brier_loss`, `log_loss`, `roc_auc_score`,
`average_precision_score`, `selective_prediction`, `evaluation.ood`). **Ausnahme ECE:** probly bildet Bins über die
maximale Klassenwahrscheinlichkeit; für das binäre Ziel "Segment richtig" wäre das `max(p, 1-p)` und würde Über- und
Unterkonfidenz vermischen. Deshalb gibt es eine eigene, binäre ECE.

### 3.8 Fehlende Werte sind nicht null

Jede Metrik ist ein `MetricValue(value, status, reason)` mit Status `ok`, `undefined` (z. B. AUROC ohne einen
einzigen Fehler), `not_available` (Methode liefert den Wert nicht) oder `unsupported` (Kombination nicht
ausführbar). Das zieht sich durch JSON, CSV und Bericht. So kann eine fehlende Zahl nie als "0,0" missverstanden
werden.

---

## 4. Schnittstellen an den Übergängen (Kurzfassung)

| Übergang | Input | Output | Typ / Dimension |
|---|---|---|---|
| Datensatz -> Engine | `sample_id: str` | `DatasetSample` | Bild `(H, W, 3) uint8` RGB; `segment_map (H, W) int32`; Segmentliste |
| Engine -> Methode | Adapter, Bild, Seed | `PanopticPrediction` | `segment_map (H, W) int32`; Segmente mit `confidence`, `uncertainty`, `components`; optionale Pixelkarten `(H, W) float32` |
| Methode -> Adapter | Bild | `PreparedInput` -> Features -> `QueryOutputs` | `pixel_values (1, 3, Hp, Wp) float32`; `class_logits (Q, K+1)`; `mask_logits (Q, Hp/4, Wp/4)` |
| Adapter -> probly | `QueryOutputs` je Sample | `TorchSample` von `TorchCategoricalDistribution` | `probabilities (S, h, w, K)` |
| probly -> Vorhersageformat | Verteilungen | Entropien/MI pro Pixel `(h, w)` -> hochskaliert `(H, W)` -> Segmentmittel | `float` pro Segment |
| Vorhersage -> Matching | GT + Vorhersage | `ImageMatch` | pro Segment Status `tp/fp/ignored` + IoU |
| Matching -> Unsicherheitsevaluation | alle Segmente eines Laufs | `SegmentScores` | `correct (N,)`, `confidence (N,)`, `uncertainty (N,)` |
| Evaluation -> Bericht | `BenchmarkResult` | `results.json`, CSVs, `report.html` | Metriken als `{value, status, reason}` |

Details mit Fehlerfällen: [architecture.md](architecture.md).

---

## 5. Weitere Designentscheidungen (von mir getroffen)

| Entscheidung | Begründung |
|---|---|
| Registry mit Importpfaden statt direkter Imports | `list-models` und Konfigurationsprüfung laden kein torch/transformers; eigene Komponenten per Dekorator. |
| Engine ohne modellspezifische `if`-Zweige | Neue Modelle/Methoden brauchen keine Änderung an der Engine. |
| Methoden prüfen **Fähigkeiten**, nicht Modellnamen | MC Dropout braucht "Feature-Caching + benannter stochastischer Kopf", nicht "Mask2Former". |
| Konfiguration lehnt unbekannte Schlüssel ab und sammelt alle Fehler | Tippfehler fallen nicht still auf Defaults zurück; man sieht alle Probleme auf einmal, bevor ein Modell geladen wird. |
| Nicht unterstützte Kombinationen werden **aufgezeichnet** | Transparenz: Der Bericht zeigt, was nicht lief und warum. |
| Cityscapes-Protokoll: val nach Städten geteilt (frankfurt = Kalibrierung, lindau + munster = Evaluation) | Checkpoints sind auf train trainiert, Test-Labels sind nicht öffentlich. Teilung nach Stadt verhindert Leakage über Aufnahmesequenzen (wird geprüft). |
| Seeds pro Bild aus SHA-256(Benchmark-Seed, Sample-ID) | Ergebnisse hängen nicht von der Reihenfolge ab, alle Methoden sehen pro Bild denselben Seed. |
| Ergebnisordner werden nie überschrieben | Kein versehentlicher Verlust von Ergebnissen. |
| Bericht liest nur gespeicherte Ergebnisse | `generate-report` funktioniert ohne Neuberechnung. |
| Toy-Modell mit geschlossen berechneten Gewichten | Echte Modell-Pipeline (Queries, Masken, Dropout) in Sekunden auf CPU testbar, ohne Training und Downloads. |
| `types.py` -> `structures.py` umbenannt | Der Name `types` überschattet das Standardmodul `types`, wenn Python im Paketordner gestartet wird. |

---

## 6. Probleme unterwegs und ihre Lösungen

| Problem | Ursache | Lösung |
|---|---|---|
| `AttributeError: 'Sequential' object has no attribute 'weight'` beim Dropout auf Mask2Former | probly verpackt `out_proj` von `MultiheadAttention`; PyTorch liest `out_proj.weight` direkt | Attention-Module von der Transformation abschirmen |
| OneFormer ließ sich nicht laden | Repository hat keine `safetensors`, nur `pytorch_model.bin` | vollständiges Repository herunterladen |
| OneFormer-Prozessor offline nicht ladbar | Metadaten kommen aus dem Dataset-Repo `shi-labs/oneformer_demo` | einmal online laden, danach Cache |
| Mask2Former-Checkpoint hat Dropout 0.0 | so trainiert | Strategie `insert` (dokumentiert als Heuristik) |
| Offizieller Konverter fand keine Dateien | erwartet den `gtFine`-Ordner, nicht die Wurzel | Test korrigiert; Doku nennt den richtigen Pfad |
| `existing`-Strategie bei frisch erzeugter Dropout-Schicht | Schicht war im Trainingsmodus -> native Referenz wäre zufällig gewesen | `prepare` verlangt jetzt Eval-Modus und meldet sonst einen Fehler |
| Black-Box-Adapter ohne Latenz | Adapter misst keine Phasen | Engine misst die Gesamtzeit selbst, wenn sie fehlt |

---

## 7. Wichtigster experimenteller Befund bisher

Auf einem Demobild (CPU, 10 Samples) erzeugt MC Dropout deutliche Schwankungen in den **Klassenlogits** einzelner
Queries (Standardabweichung bis ~5), aber die **pixelweise Klassenverteilung** ändert sich kaum (mittlere Mutual
Information 0,0001–0,004, also etwa zwei Größenordnungen kleiner als die totale Entropie). Ob die epistemische
Komponente trotzdem falsche Segmente gut **sortiert**, kann erst der Cityscapes-Lauf zeigen. Das ist ein inhaltlich
interessanter Punkt für die Auswertung. Die Engine warnt automatisch, wenn Samples gar nicht variieren. Zahlen:
[limitations.md](limitations.md#experimental-check-of-mc-dropout-on-the-real-models).

---

## 8. Status

| Status | Was |
|---|---|
| **Implementiert und getestet** | Datenverträge, Registry, Konfiguration + Validierung, Engine, PQ-Evaluation (gegen offiziellen Code geprüft), Unsicherheitsmetriken, synthetischer Datensatz, Cityscapes-Adapter (mit künstlichen Dateien; identisch zum offiziellen Konverter), Toy-Modell, `native`, `mc_dropout`, Ergebnisse JSON/CSV, HTML-Bericht, CLI, Erweiterungsbeispiel |
| **Experimentell geprüft** | Mask2Former- und OneFormer-Adapter und MC Dropout auf einem echten Straßenbild (CPU) |
| **Blockiert** | Cityscapes-Referenzexperiment: keine Daten auf diesem Rechner |
| **Nicht begonnen** | weitere probly-Methoden, CARLA und andere Erweiterungen |

---

## 9. Nächste Schritte auf dem GPU-PC

```bash
git clone <repo> && cd <repo>
uv sync                      # installiert alle Abhängigkeiten inkl. Gruppe "segbench" (über "dev")
uv run pytest tests/probly_segbench -q    # alle Tests; Modell-Tests laufen, sobald die Checkpoints im Cache sind
```

1. Cityscapes herunterladen (Konto nötig): `leftImg8bit_trainvaltest.zip` und `gtFine_trainvaltest.zip` in denselben
   Ordner entpacken.
2. In `src/probly_segbench/configs/cityscapes_smoke.yaml` und `cityscapes_reference.yaml` `dataset.params.root`
   setzen.
3. Prüfen, ohne Inferenz:
   `uv run python -m probly_segbench validate-config --config src/probly_segbench/configs/cityscapes_reference.yaml`
   (prüft Dateien, Splits, Leakage, Modell-Methoden-Kompatibilität).
4. Kurzer Probelauf (3 Bilder, halbe Auflösung):
   `uv run python -m probly_segbench run --config src/probly_segbench/configs/cityscapes_smoke.yaml`
5. Vollständiger Lauf (233 Bilder x 2 Modelle x 2 Methoden):
   `uv run python -m probly_segbench run --config src/probly_segbench/configs/cityscapes_reference.yaml`
   `--output <ordner>` legt den Zielordner fest, `--max-images N` begrenzt die Bildanzahl.
6. `report.html` im Ergebnisordner öffnen. Bei Bedarf neu erzeugen:
   `uv run python -m probly_segbench generate-report --results <ordner>`.

Danach: weitere probly-Methoden nach [extending.md](extending.md) (naheliegend als Nächstes: DropConnect und
Temperature Scaling, beide ohne Training).
