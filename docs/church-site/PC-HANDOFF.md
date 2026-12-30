# Übergabe an den Transkriptions-PC

Arbeitsbranch [feat/church-site-export](https://github.com/asw-02/multilingual-sermon-asr/tree/feat/church-site-export). Der PC benötigt keinen Zugriff auf die Datenbank der Website. Ausschließlich freigegebene Aufnahmen und Liedaufträge verwenden. Die Anleitung setzt Windows mit PowerShell voraus.

## 1. Code und Laufzeit prüfen

In einem vorhandenen Checkout zuerst `git status --short --branch` prüfen. Bei eigenen Änderungen einen separaten Checkout verwenden. Für einen frischen Ordner genügt

```powershell
git clone --branch feat/church-site-export https://github.com/asw-02/multilingual-sermon-asr.git
Set-Location multilingual-sermon-asr
git log -1 --oneline
nvidia-smi
```

Bei einer bestehenden sauberen Arbeitskopie im Repo

```powershell
git fetch origin
git switch feat/church-site-export
git pull --ff-only origin feat/church-site-export
```

Für ein neues Archiv der [Einrichtung](../../README.md#installation) folgen. `.\Setup.ps1` installiert die regulären Archivmodelle und startet Docker. Das braucht viel Platz und Netzzeit. Bei einem vorhandenen Archiv nur die Python-Abhängigkeiten aktualisieren. Die bisherige Modellwahl für Tamil und Deutsch beibehalten. Das Embedding-Modell kommt separat hinzu.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements-sermon.txt
& $python -m pytest -q
```

## 2. Lokales Modell einmal einrichten

Das Archiv nutzt standardmäßig den eigenen Docker-Dienst auf Port 11438. Mit installiertem NVIDIA-Docker-Support auf dem PC die GPU-Variante starten. Ein laufendes Archiv vor dem Wechsel der Konfiguration regulär beenden.

```powershell
$env:SERMON_GPU = '1'
docker compose -f compose.yaml -f compose.gpu.yaml up -d qwen
docker compose exec -T qwen ollama pull qwen3-embedding:8b
$endpoint = 'http://127.0.0.1:11438'
```

Bei bereits eingerichtetem nativem Ollama stattdessen `$endpoint = 'http://127.0.0.1:11434'` verwenden und das Modell dort installieren. Für Zusammenfassungen benötigt diese Instanz auch das für die Archiv-App konfigurierte Sprachmodell. Beide Installationen haben getrennte Modellspeicher.

```powershell
$env:SERMON_OLLAMA = $endpoint
$models = (Invoke-RestMethod "$endpoint/api/tags").models
$entry = @($models | Where-Object name -eq 'qwen3-embedding:8b')
if ($entry.Count -ne 1) { throw 'Embedding-Modell fehlt.' }
$digest = $entry[0].digest -replace '^sha256:', ''
if ($digest -cnotmatch '^[a-f0-9]{64}$') { throw 'Modellkennung ungültig.' }
Write-Output $digest
```

Diesen Digest einmal gemeinsam mit dem Website-Betreiber freigeben. Bei vorhandener Konfiguration muss der Wert übereinstimmen. Änderungen am Modell vor einer Neuberechnung gesondert prüfen. Den freigegebenen Wert beim nächsten Start wiederverwenden. Die Website und das Archiv müssen denselben Wert kennen.

```powershell
$env:LOCAL_EMBEDDING_WEIGHTS_SHA256 = $digest
& $python -m sermon.check_embedding
if ($LASTEXITCODE -ne 0) { throw 'Erst den Modelltest klären.' }
.\Start-Archive.ps1 -Browser
```

Der Test verwendet nur zwei erfundene Sätze. Er fordert für Tamil und Deutsch jeweils ein echtes Embedding an und prüft je 1.024 normierte Werte sowie die Wiederverwendung des Cache. Ein erfolgreiches Ergebnis enthält zweimal `1024 dimensions, norm and cache OK`. Die GPU-Auslastung währenddessen in einem zweiten Fenster mit `nvidia-smi -l 1` beobachten. Die Laufzeit wird ausgegeben. Ein erfolgreicher Modelltest belegt noch keine Transkript- oder Empfehlungsqualität.

Die Variablen gelten für dieses PowerShell-Fenster und seine Kindprozesse. Bei späteren Starts den eingerichteten Dienst starten, `SERMON_OLLAMA` und `LOCAL_EMBEDDING_WEIGHTS_SHA256` erneut setzen und dann das Archiv aus demselben Fenster starten. Keine automatische Übernahme einer neuen Modellkennung.

## 3. Gemeinsamer Pilot

1. **Predigt** – Die finale Audiodatei unverändert in das Archiv und in eine Testpredigt auf der Website laden. Die lokale Verarbeitung abschließen. Unter **Transcript** die tatsächlich gesprochenen Sprachen, Namen, Bibelstellen, Überlappungen, fehlende Antworten und Wortmarken prüfen. Eine Übersetzung der Zusammenfassung ersetzt keine gesprochene Verdolmetschung.
2. Unter **Export → Website export** bestätigen und **Download website JSON** wählen. Nur diese Datei übergeben. Der normale Archivexport **All data** enthält andere, private Felder. Nach einer Korrektur neu prüfen und exportieren. Die App exportiert derzeit ohne Kapitel.
3. **Lieder** – Auf der Startseite des Archivs **Process a website song request** öffnen. Eine Auftragsdatei der Testwebsite auswählen und **Process songs and download** wählen. Die Endung der Datei identifiziert den jeweiligen Stapel. Aufträge enthalten vollständige Texte und bleiben privat. Die Ergebnisse enthalten Zuordnungen und Vektoren.
4. Die beiden Ergebnisdateien im Website-Admin erst prüfen und dann übernehmen. Den zweiten Import ohne Änderungen ausprobieren. Anschließend eine Liedzeile in der Testumgebung ändern. Der alte Auftrag soll abgelehnt werden.
5. Zwei Aufnahmen mit zehn Hörproben pro Aufnahme und mindestens 20 Lieder prüfen. Vor einer Freigabe Zeiten, Speicherspitzen, fehlerhafte Zuordnungen und die Qualität der ersten fünf Empfehlungen festhalten. Keine produktive Umstellung ohne Auswertung.

## Fehlerbehebung

| Beobachtung | Nächster Schritt |
|---|---|
| Modell fehlt oder falscher Digest | Instanz und Port prüfen. Den freigegebenen Digest mit `/api/tags` vergleichen. |
| Speicher knapp | Transkription und Export nacheinander durchführen. Andere GPU-Programme schließen. Bei Bedarf lokale CPU-Ausführung prüfen. Modellwechsel erfordern ein getrenntes Profil. |
| Datei wurde während der Prüfung geändert | Archiv neu laden, Änderungen durchsehen und neu bestätigen. |
| Zusammenfassung veraltet | Unter **Overview** nach der letzten Textkorrektur bearbeiten oder neu erzeugen. |
| Export unterbrochen | Mit demselben Modell erneut starten. Gültige Textvektoren liegen unter `.sermons/.embeddings/`. |
| Website meldet eine andere Aufnahme | Dieselbe Originaldatei wählen. Ein neuer Zuschnitt oder eine Umkodierung verändert die Prüfsumme. |

Für die Kommandozeile siehe [Exportbefehle](README.md). Aufnahmen, Cache, Aufträge und Ergebnisdateien außerhalb von Git und öffentlichen Freigaben halten. Die Datenübertragung erfolgt manuell.
