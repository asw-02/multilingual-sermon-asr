# Gemeinsames Austauschformat v1

[Zur Planung](README.md) · [Maschinenlesbares Schema](exchange-v1.schema.json)

Die Website führt die versionierte Vertragsdatei. Das ASR-Repo übernimmt für jede Freigabe eine Kopie mit den drei Beispielen. Beide Testläufe nutzen die gleichen Dateien. V1 wird derzeit im lokalen Dateiaustausch erprobt. Die HTTP-Routen für Vorschau und Übernahme sind geplant.

| `type` | Richtung | Beispiel |
|---|---|---|
| `sermon` | PC → ausgewählte Predigt auf der Website | [sermon.json](examples/sermon.json) |
| `songs-request` | Website → PC | [songs-request.json](examples/songs-request.json) |
| `songs-result` | PC → Website | [songs-result.json](examples/songs-result.json) |

Die Beispiele enthalten erfundene Testdaten und künstliche Einheitsvektoren. Der Testwert von `weightsSha256` besteht aus 64 Nullen. Ausschließlich Tests dürfen ihn freigeben. Die Beispieldatei für eine Predigt bezieht sich auf die UTF-8-Bytes von `cgm-test-audio-v1` ohne Zeilenumbruch. Beim Importtest die Medienquelle damit simulieren. Dies ist keine echte Aufnahme.

Für den Vergleich beider Implementierungen markiert der Beispielvektor der Predigt den Index 0 mit einer Eins. Die drei Liedvektoren markieren die Indizes 1, 2 und 3. Alle anderen Werte sind null. Der tamilische erste Abschnitt enthält fünf Wortanfänge, die deutsche Antwort nur eine Segmentzeit. Die abschließende tamilische Passage hat keine deutsche Entsprechung.

## 1. Gemeinsame Grenzen

- UTF-8 ohne BOM, ein JSON-Objekt, `version = 1`. Keine unbekannten Felder, mehrfachen Schlüssel, nicht endlichen Zahlen, eingebetteten Audiodateien, Pfade oder externen Verweise. Rohgröße höchstens 8 MiB je Datei. Schon beim Einlesen mitzählen. Die Fachregeln unten ergänzen das Schema.
- `profile` enthält `id`, `weightsSha256`, `dimensions` und `encoding`. Die Kennung legt Dokumentformat, Textaufteilung, Modell und Nachbearbeitung fest. Die Prüfsumme bezeichnet die in beiden Installationen vereinbarte Modellversion der lokalen Laufzeit. Den tatsächlichen Paketdigest beim Einrichten erfassen. Der PC prüft ihn vor der Berechnung. Die Website akzeptiert exakt das konfigurierte Profil.
- Pilot `qwen3-embedding-8b-doc1024-v1`. Für alle Eingaben denselben Dokumentmodus ohne Suchpräfix nutzen. Die ersten 1.024 Werte des vollen Vektors auswählen, danach auf Länge eins normieren. Bei einer normierten Länge von null oder zu langer Eingabe abbrechen. Keine stillschweigende Kürzung des Texts. Ein geändertes Modell, andere Gewichte, Dimensionen oder Textregeln erfordern eine neue Profilfreigabe und Neuberechnung.
- `f32le-base64` steht für genau 1.024 aufeinanderfolgende Float32-Werte in Little Endian, Standard-Base64 mit Padding, ohne Leerzeichen. Das sind 4.096 Bytes bzw. 5.464 Zeichen pro Vektor. Nach strengem Dekodieren die Länge, alle Werte auf Endlichkeit und die L2-Norm im Intervall 0,999–1,001 prüfen. Wiederkodierung muss identisch sein. Vorhandenes `src/lib/vectorCodec.ts` wiederverwenden.
- `provider = local` und `model = <profile.id>@<weightsSha256>` werden von der Website gebildet. Bei jedem Vergleich müssen Provider, Modell und Dimension stimmen. Ein Hash prüft Gleichheit, keine Urheberschaft. Import nur aus dem geprüften lokalen Archiv über berechtigte Konten.

## 2. Predigt

**Zuordnung.** Die Website wählt die Predigt über das geöffnete Formular. `audioSha256` ist der SHA-256-Wert in Kleinbuchstaben über die originalen Dateibytes, vor Dekodierung oder Resampling. Dateiname, Dauer und Medien-ID sind keine ausreichenden Ersatzwerte. Das bestehende `sermon-transcripts.sourceHash` ist eine Aufnahmerevision der Website und bleibt davon unabhängig.

**Zeitachse.** `durationMs`, `startMs`, `endMs` sowie `wordStartsMs` sind ganzzahlige, absolute Millisekunden ab Beginn der Aufnahme. Alle Indizes beginnen bei 0. Jedes Segment braucht `0 ≤ startMs < endMs ≤ durationMs`. Die Startzeiten sind aufsteigend sortiert. Echte Überschneidungen verschiedener Sprecher bleiben erhalten. Bei gleichen Starts die Reihenfolge der Quelldaten erhalten. Gleichzeitige Sprache auf einem gemischten Kanal verlangt Hörkontrolle. Die Einzelansicht des Players markiert jeweils ein Segment.

- `lang` ist `ta` oder `de`. Keine Zuordnung anhand einer festen Sprecher-ID. `text` enthält bestätigten Text, außen getrimmt, mit genau einem normalen Leerzeichen zwischen Wörtern. Zeichen in tamilischer Schrift, Namen und Satzzeichen erhalten. Leere Erkennungen vor dem Export klären.
- `wordStartsMs` ist optional. Wenn vorhanden, genau ein streng aufsteigender Start pro durch Leerzeichen getrenntem Wort im Segment. Das Wortende ist der nächste Start bzw. das Segmentende. Der Webplayer erhält Sekunden in `{s, e, l, w}`, mit `w` als Liste von `[Beginn, Ende, Text]`. Nur bei passenden Zeitmarken wortweise hervorheben. Fehlen sie, wird der ganze Abschnitt als ein zeitlich markierter Textblock gespeichert.
- `references` nennt einen im deutschen Parser lesbaren Verweis und den Index des belegenden Segments. Aus dem lokalen Feld `evidence` zuerst die Quell-ID auf die neue Segmentnummer abbilden. Für Mehrfachnennungen mehrere Positionen erlauben. Im Suchindex bleibt der erste gültige Beleg. Ungültige oder nur vermutete Verweise vor Freigabe prüfen.
- `summary` enthält den deutschen und tamilischen Kurztext samt Titelvorschlägen und `model` oder ist `null`. Eine nach Textänderung veraltete Zusammenfassung wird neu erstellt oder ausdrücklich weggelassen. `chapters` ist leer oder enthält 2–12 geprüfte deutsche Titel. Erster Beginn bei 0, weitere an Segmentanfängen mit mindestens 30 Sekunden Abstand. `chapterModel` ist bei leerer Liste `null`, sonst Modellname oder `manual`. Weder Titel noch Prediger der Website werden überschrieben.

**Abschnitte für die Suche nach verwandten Predigten.** Die Liste `chunks` ist eine lückenlose Partition der Segmente in ihrer ursprünglichen Reihenfolge. `first` ist der Index des ersten Segments, `count` die Anzahl. Jedes Segment kommt einmal vor. Ein Abschnitt endet vor dem nächsten Kapitel. Innerhalb eines Kapitels wird vor dem nächsten Segment geteilt, wenn dessen Aufnahme die Spanne über 90 Sekunden oder den verbundenen Text über 900 Unicode-Codepunkte bringen würde. Der erste Eintrag steht immer für sich, falls er beide Grenzen allein nicht einhalten kann. Zeitspanne vom ersten Beginn bis zum größten Ende rechnen. Wörter und Segmente bleiben vollständig.

`textSha256` wird aus genau dem UTF-8-Text für das Modell berechnet. Zuerst steht, falls vorhanden, der aktuelle Kapiteltitel in einer eigenen Zeile. Danach folgt je Segment eine Zeile `ta: <text>` oder `de: <text>`, getrennt durch LF, ohne abschließenden Zeilenumbruch. Den Titel bei der Zeichengrenze mitzählen. Die Website prüft Partition, Kapitelgrenzen und rekonstruierte Texte. Sie speichert die Zeitbereiche und konkatenierten Vektoren und berechnet den normierten arithmetischen Mittelwert selbst. Ein Mittelwert der Länge null ist ungültig.

## 3. Lieder

Die Website liest `locale: 'all'` ohne Sprachfallback. Eine Datei enthält höchstens 50 Lieder, sortiert nach positiver numerischer `songId`. Die `nr` dient zur Kontrolle. Ein Lied bleibt stets in einer Datei. Die Varianten stehen in dieser Reihenfolge.

| `variant` | Quelle | Feld in `song-embeddings` |
|---|---|---|
| `original` | Original nach `songbookOf(nr)`, stets vorhanden | `vector` + `sourceHash` |
| `de` | Vorhandene vollständige deutsche Fassung eines tamilischen Lieds | `vectorDe` + `sourceHashDe` |
| `taLatin` | Vorhandener vollständiger Umschriftsatz aus Titel und Text | `vectorTaLatin` + `sourceHashTaLatin` |

- Der Auftrag umfasst für jedes geänderte Lied **alle aktuellen Varianten**, jede genau einmal. So kann der Import auch entfernte Varianten erkennen. Ist das Original unvollständig, meldet die Website es separat und schließt alte Treffer aus.
- `text` enthält den getrimmten Titel, LF und den getrimmten Liedtext. Die Website erzeugt `sourceHash` mit `hashSongEmbeddingSource({title, songtext})` aus `src/lib/songEmbeddings.ts`. Das ist der Hash über die kompakte JSON-Darstellung beider Felder. Ein Hash allein über `text` wäre ein anderer Wert. Der PC übernimmt `sourceHash` unverändert und verwendet für seinen Cache zusätzlich einen Hash des tatsächlichen Eingabetexts.
- `batchId` wird von der Website für die sortierte Liste als SHA-256 über die UTF-8-Bytes von `JSON.stringify([profile.id, profile.weightsSha256, tuples])` gebildet. `tuples` enthält je Variante `[songId, nr, variant, sourceHash]`. Der PC gibt `batchId` und die vollständige Zuordnung zurück und ersetzt jedes `text` durch `vector`.
- Die Website bildet für die im Ergebnis enthaltenen Lied-IDs die erwartete Liste aus den aktuellen Daten erneut. Stimmen Profil, Nummer, Varianten, Einzelhashes oder `batchId` nicht mehr, wird die ganze Datei abgelehnt. Eine neu hinzugekommene Variante führt ebenfalls zu diesem Konflikt. Fehlende optionale Felder werden nur nach diesem Abgleich auf `null` gesetzt.
- Ein Lied mit unveränderten aktiven Quellen, aber abweichenden Ergebnisvektoren wird als Konflikt gemeldet. Ein Wechsel des Profils ist ein eigener, kontrollierter Vorgang. Eine reguläre Wiederholung derselben Datei ändert weder Daten noch Zeitstempel.

## 4. Vorschau und Bestätigung

Die Datei ist der unveränderte Request-Body mit Inhaltstyp `application/json`. Die Vorschau berechnet einen Fingerabdruck aus Datei, Ziel und aktueller Revision. **Übernehmen** sendet dieselben Bytes mit `If-Match` und dem in der Vorschau erhaltenen ETag. Unter Sperre werden alle Invarianten erneut geprüft. Bei bereits identischem Ziel hat die harmlose Wiederholung Vorrang. Ein anderes Ergebnis darf niemals eine seit der Vorschau geänderte Fassung unbemerkt ersetzen.

| Status | Verhalten |
|---|---|
| 200 | Vorschau oder Übernahme mit Anzahl neu, ersetzt, unverändert und Hinweisen |
| 400 / 415 | Ungültiges JSON bzw. falscher Inhaltstyp |
| 401 / 403 | Fehlende Anmeldung bzw. fehlende Berechtigung |
| 404 | Gewählte Predigt oder verknüpfte Aufnahme fehlt |
| 409 / 412 | Quelle, Profil oder Auftrag passt nicht mehr bzw. Vorschau veraltet |
| 413 / 422 | Größenlimit bzw. fachliche Prüfung verletzt |
| 428 | Bestätigung ohne Vorschaukennung |

Fehler nennen Feldpfad und knappen Grund. Keine vollständigen Texte, Aufnahmen oder Vektoren in Protokollen. Ein technischer Fehler rollt die gesamte Datei zurück. Es gibt keinen Schalter zum Überspringen der Prüfungen.
