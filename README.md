# PGM Lab: c-PGM, k-PGM e r-PGM

**Versione 5.5.0**

Applicazione Streamlit per confrontare le tre formulazioni equivalenti descritte in
*Computational Complexity Analysis of Quantum-Inspired Pretty Good Measurement
Classifiers*:

- **c-PGM** nel tensor space esplicito, di dimensione `d**c`;
- **k-PGM** nella rappresentazione duale, tramite il kernel
  `k(x, z) = <x, z>**c`;
- **r-PGM** (Rc-PGM nel paper) nella base del sottospazio simmetrico, di dimensione
  `comb(d + c - 1, c)`.

L'app mostra accuratezza, accordo campione-per-campione, scarto tra gli score,
rank numerico, tempi osservati e complessità teoriche di tempo e memoria. Dopo il
training costruisce inoltre una dilatazione di Naimark della PGM, ne disegna il
circuito Qiskit e verifica le sue probabilità sul test set.

I tre classificatori sono quelli del pacchetto **qunica** (`qunica/classifiers`):
`CPGM`, `KPGM` e `RcPGM`. L'app li usa direttamente per training e predizione.

## Interfaccia

- **Barra laterale.** In alto ci sono il logo, il badge del progetto e il
  selettore di lingua IT/EN, poi le quattro pagine dell'app. Sotto si trovano i
  **Dati e parametri PGM**, validi per tutte le pagine: dataset, caricamento di
  un dataset personale, numero di copie `c`, budget RAM, riduzione PCA manuale ed
  expander **Impostazioni avanzate** (quota test, seed iniziale, prior, numero di
  seed di valutazione, soglia spettrale `tol`). Da chiuso, l'expander riporta in
  una riga i valori in uso. In fondo, alcuni chip riassumono backend previsto,
  qubit del circuito e stato del run.
- **Classificazione PGM.** Box **Dimensioni e fattibilità**, pulsante **Esegui la
  valutazione multi-seed** e risultati in quattro schede: *Riepilogo multi-seed*,
  *Encoding e rescaling*, *Classificazione test*, *Equivalenza e diagnostica*.
- **Confronto classificatori.** Confronto del PGM con uno o più dei 17
  classificatori standard (6 preselezionati, pulsanti *Seleziona tutti* e
  *Ripristina la selezione predefinita*) sul dataset scelto nella barra laterale.
  I risultati sono una classifica per balanced accuracy con verdetti e CSV, un
  forest plot delle differenze, una heatmap classificatori × metriche e, per i
  dataset con più di due classi, il recall per classe e le matrici di confusione.
  Il confronto salva anche il run PGM, che diventa il run corrente del
  laboratorio.
- **Laboratorio quantistico.** Una riga di stato indica il run in uso e se i
  parametri sono cambiati. Seguono circuito logico, classificazione test dal
  circuito, validazione matematica, ottimizzazione certificata, esecuzione su
  simulatori o QPU ed export.
- **Guida e teoria.** Significato dell'equivalenza tra le formulazioni, note sulla
  complessità e download della guida PDF nella lingua attiva.

Parametri e risultati restano gli stessi quando si cambia pagina o lingua. Lo
stile segue il mockup approvato: font Hanken Grotesk e accenti nel viola
`#6F42C1` (`.streamlit/config.toml`).

## Aggiornamenti di dicembre 2026 (versione 5.5.0)

- **Classificatori qunica.** `pgm_core.py` usa `CPGM`, `KPGM` e `RcPGM` di
  `qunica/classifiers`, con gli encoding di qunica (`amplit`, `stereo` con
  `rescale`). qunica dipende da PyTorch: `requirements.txt` installa
  `torch==2.5.1` (su Linux dalla build CPU).
- **Backend scelto con i proxy dell'articolo.** Il backend esatto è scelto tra
  r-PGM, k-PGM con feature esplicite (`KPGM(solver="auto")`) e k-PGM denso,
  sommando costo di training e costo di predizione sul test set, con il vincolo
  del budget di memoria. `complexity.py` riporta le formule dell'articolo,
  compresa la riga della k-PGM con feature esplicite, e la pagina di
  classificazione mostra le condizioni dell'articolo con i valori del dataset.
- **Soglia assoluta `tol`.** Default `1e-10` come nell'articolo, regolabile da
  `1e-4` a `1e-12`. La stessa soglia assoluta vale per i tre classificatori e per
  il circuito quantistico, che riproduce `RcPGM.predict_proba` entro `1e-12`.
- **Prior uniformi di default.** Con prior empirici, sui dataset sbilanciati la
  PGM tende a predire la classe maggioritaria; i prior uniformi
  (`class_weight='balanced'` in qunica) sono ora la scelta predefinita.
- **Nuova interfaccia.** Barra laterale con i parametri, quattro pagine, schede
  dei risultati e stile del mockup (vedi *Interfaccia*). Le guide PDF sono state
  rigenerate con il nuovo layout.
- **Confronto con più classificatori.** `multi_comparison.py` valuta il PGM una
  volta sola e addestra ogni classificatore scelto sugli stessi split e seed, con
  tuning a 3 fold sul solo training; ogni coppia (split, classificatore) resta in
  cache. Il verdetto per ciascun classificatore usa il test t appaiato sulla
  balanced accuracy dei seed (la stessa statistica dell'intervallo al 95%) con la
  **correzione di Holm** per i confronti fatti insieme; la classifica riporta
  anche il p corretto. Per i dataset multiclasse la pagina aggiunge il recall
  medio per classe, una frase che indica la classe dove il PGM perde più terreno
  e le matrici di confusione affiancate per un seed a scelta.
- **Full comparison rimosso.** Il confronto su tutti i dataset binari del
  catalogo con un solo classificatore è stato tolto: ogni dataset binario può
  essere scelto nella barra laterale e confrontato con più classificatori insieme.

## Novità della versione 5.5.0

- il comando principale **Esegui la valutazione multi-seed** è stato spostato
  subito prima dei risultati PGM, dopo il confronto opzionale, così comando e
  output appartengono allo stesso flusso visivo;
- sezioni, pulsanti e schede sono ora separati da contenitori più leggibili e i
  controlli interattivi hanno un contrasto lievemente maggiore, mantenendo il
  tema sobrio e responsivo;
- una mappa delle attività e il laboratorio quantistico mostrano fin dall'inizio
  circuito logico, classificazione test, validazione, optimizer, esecuzione ed
  export. I comandi non ancora utilizzabili restano visibili ma disabilitati;
- il limite prudenziale per materializzare la dilatazione esatta è stato esteso
  da 9 a 10 qubit. Sintesi, optimizer ed esecuzione gate-by-gate restano isolati
  e limitati a 8 qubit; il campionamento ideale può essere usato anche quando la
  sintesi è troppo onerosa;
- quando un circuito resta troppo grande, l'app non riduce mai le feature da sola:
  mantiene la classificazione completa, mostra lo schema dimensionato e indica
  il massimo numero di componenti PCA che l'utente può scegliere volontariamente;
- accanto ai selettori di lingua è presente un piccolo badge illustrato del
  progetto. Le guide bilingui e i test di interfaccia sono allineati alla nuova
  organizzazione;
- tutti i simulatori e provider della versione 5.4.0 restano invariati. Non sono
  state modificate formule, preprocessing, selezione dell'encoding, score o
  predizioni della PGM.

## Novità della versione 5.4.0

- il menu dei simulatori è stato ampliato senza modificare classificazione,
  preprocessing, dataset, circuiti o provider hardware già presenti;
- oltre al campionatore PGM ideale e a Qiskit Aer sono disponibili Qiskit
  BasicSimulator, IBM Fake Backend con snapshot di rumore, Amazon Braket Local
  state-vector e density-matrix, AQT Offline ideale/rumoroso e AQT Cloud;
- i simulatori IBM, Braket Local e AQT Offline non richiedono credenziali; AQT
  Cloud usa un token personale e mostra dinamicamente soltanto le risorse
  autorizzate;
- ogni nuovo motore riceve esclusivamente un circuito che ha superato la stessa
  ottimizzazione isolata e certificazione numerica già usata da Aer e dai
  provider remoti;
- disponibilità dei moduli, qubit, shot e limiti AQT vengono controllati prima
  dell'esecuzione. Un provider assente o non raggiungibile produce un messaggio
  locale e non interrompe l'app;
- dipendenze, installer macOS, configuratore delle credenziali, interfaccia
  bilingue, test automatici e guide PDF sono allineati alla nuova versione.

## Novità della versione 5.3.0

- nel catalogo è ora presente un upload drag-and-drop per dataset personali in
  formato CSV, TSV/TXT o XLSX; target e feature numeriche possono essere
  verificati prima che il dataset venga aggiunto al selettore principale;
- l'ingestione applica limiti di dimensione, controlli sulla struttura, sulle
  classi e sugli identificativi, rimuove le righe senza target e conserva i valori
  mancanti delle feature per l'imputazione train-only di ogni seed;
- i dataset caricati sono utilizzabili nella valutazione PGM, nel confronto con un
  classificatore standard e, se binari, nel full comparison;
- i dati personali e i modelli derivati restano nella sessione e non entrano nella
  cache condivisa usata per i dataset pubblici; la rimozione cancella anche i
  risultati dipendenti dal file;
- la quota test mostra soltanto valori compatibili con la rappresentazione di tutte
  le classi nei due lati dello split stratificato;
- in fondo alla pagina è disponibile una guida PDF illustrata di 10 pagine. La
  lingua del file segue automaticamente la bandiera italiana o inglese;
- manifest, test di versione e generatore riproducibile impediscono di pubblicare
  silenziosamente una guida non allineata a una futura versione dell'app.

## Novità della versione 5.2.2

- il full comparison distingue ora una reale uguaglianza numerica da un risultato
  statisticamente **non conclusivo**, evitando la precedente etichetta generica
  `TIE`;
- la tabella mostra balanced accuracy media ± deviazione standard, differenza in
  punti percentuali con intervallo di confidenza al 95% e percentuale di seed
  favorevoli a ciascun classificatore;
- colori verde, rosso, giallo e grigio separano rispettivamente vittoria PGM,
  vittoria del concorrente, vantaggio non conclusivo e pareggio esatto;
- il grafico delle differenze visualizza anche gli intervalli di confidenza;
- il margine superiore responsive è stato corretto affinché le bandiere non siano
  coperte dalla barra di Streamlit su desktop, tablet o smartphone.

## Novità della versione 5.2.1

- correzione compatibile del confronto multi-seed quando un deployment o una
  cache precedente non contiene ancora il campo `computational_backend`;
- invalidazione della cache 5.2.0 per impedire il riuso di risultati incompleti;
- selezione protetta del backend esatto calcolato direttamente (k-PGM o r-PGM).

La versione 5.2.1 mantiene inoltre tutte le novità statistiche e di gestione
delle feature introdotte nella 5.2.0.

## Novità della versione 5.2.0

- La classificazione usa per impostazione predefinita **tutte le feature
  originali**. Non esiste più alcuna riduzione automatica legata alle dimensioni
  del circuito.
- La PCA è disponibile esclusivamente mediante l'opzione esplicita **Richiedi
  manualmente una riduzione PCA**; l'utente sceglie il numero di componenti e la
  trasformazione viene riappresa sul solo training set di ogni split.
- Il backend numerico viene scelto senza modificare i dati: l'app usa **r-PGM**
  quando la dimensione simmetrica è più piccola della matrice Gram, altrimenti
  usa **k-PGM**. c-PGM e la formulazione non materializzata conservano gli stessi
  score esatti senza ripetere diagonalizzazioni equivalenti.
- Il pulsante principale valuta la PGM su più split stratificati. Il default è
  di 10 seed consecutivi e l'interfaccia riporta media e deviazione standard di
  balanced accuracy, accuracy, F1 macro e Kappa di Cohen, oltre al dettaglio di
  ciascun seed.
- La scelta automatica dell'encoding e del fattore di rescaling continua a usare
  esclusivamente i training set, ma è ora guidata dalla **balanced accuracy**.
- Anche il confronto con i classificatori standard è appaiato sugli stessi seed:
  ogni modello viene ottimizzato dentro il proprio training set e tutte le
  metriche sono presentate come media ± deviazione standard. Il full comparison
  applica la stessa regola a ogni dataset binario.
- Un solo split, identificato chiaramente come *seed di riferimento*, viene usato
  per confusion matrix, dettaglio campione-per-campione e costruzione del circuito;
  non sostituisce le statistiche multi-seed.

Le sezioni successive costituiscono il changelog storico; quando descrivono una
modalità automatica quantum-ready precedente, tale comportamento è sostituito
dalle regole della versione 5.5.0. Le parti sul full comparison e sul confronto
con un solo classificatore sono superate dal confronto con più classificatori
descritto in *Aggiornamenti di dicembre 2026*.

## Correzione della versione 5.1.1

- Il confronto invalida esplicitamente le cache di esperimenti create prima
  dell'introduzione dei dati grezzi `X_train_raw` e `X_test_raw`.
- Se Streamlit conserva comunque un risultato precedente durante un hot reload,
  l'app ricostruisce deterministicamente lo stesso split train/test dai parametri
  dell'esperimento e ne verifica le etichette prima del confronto. Questo elimina
  il possibile errore `KeyError: 'X_train_raw'` senza cambiare predizioni o metriche.

## Novità della versione 5.1.0

- La nuova sezione opzionale **Confronto con altri classificatori** si trova tra
  il controllo dimensionale e i risultati PGM. Non viene eseguita dal pulsante
  principale: parte esclusivamente quando l'utente abilita la sezione e preme uno
  dei suoi pulsanti.
- La PGM con encoding e rescaling scelti automaticamente può essere confrontata
  con 17 modelli: rete neurale/MLP, Random Forest, Bernoulli e Gaussian Naive
  Bayes, k-NN, QDA, LDA, regressione logistica, Extra Tree, Extra Trees, SVM RBF
  e lineare, HistGradientBoosting, Gradient Boosting, AdaBoost, Decision Tree e
  Ridge Classifier.
- Il confronto singolo usa esattamente lo stesso split train/test della PGM. Ogni
  imputazione, scaling e ricerca degli iperparametri del concorrente è appresa
  soltanto sul training set mediante una grid search compatta stratificata; il
  test set viene valutato una sola volta.
- Il riepilogo comprende balanced accuracy, accuracy, precision e recall macro,
  F1 macro, Kappa di Cohen, coefficiente di Matthews e ROC-AUC macro, oltre a
  grafico comparativo, matrici di confusione normalizzate, tempi e parametri
  selezionati.
- Il vincitore viene dichiarato soltanto se l'intervallo percentile al 95% di un
  bootstrap stratificato e appaiato della differenza di balanced accuracy esclude
  zero. In caso contrario il risultato è esplicitamente **TIE / non conclusivo**.
- **Full comparison** applica la stessa procedura a tutti i dataset binari del
  catalogo e produce matrice WIN/TIE/LOSS, riepilogo delle vittorie e grafico
  delle differenze. Usa cache, due fold di tuning e bootstrap vettorializzato per
  contenere i tempi; un eventuale errore di download su un dataset non interrompe
  gli altri confronti.
- Tutti i nuovi controlli, messaggi, tabelle e grafici sono disponibili sia in
  italiano sia in inglese e conservano il layout responsivo sui dispositivi
  mobili.

## Novità della versione 5.0.0

- Prima del training finale, l'app confronta automaticamente l'encoding in
  ampiezza con normalizzazione L2 e l'encoding stereografico definito dalla
  proiezione inversa. Per quest'ultimo esegue una grid search train-only sui
  fattori `t = 0.1, 0.2, 0.5, 1, 2`.
- La selezione non consulta mai il test set: usa una validazione stratificata
  interna al training, riapprendendo imputazione, scaling ed eventuale PCA dentro
  ogni fold. Per i training più grandi usa un holdout stratificato su al massimo
  500 campioni, così il costo resta controllato.
- Per evitare di scegliere lo stereografico a causa di fluttuazioni marginali,
  esso deve superare la baseline di oltre 0,5 punti percentuali; in caso contrario
  resta l'encoding in ampiezza.
- L'interfaccia riporta encoding selezionato, fattore `t`, accuratezza di
  validazione, miglioramento e tabella di tutti i candidati. La configurazione
  vincente è poi usata senza eccezioni da c-PGM, k-PGM, r-PGM, circuito,
  simulatori e QPU.
- Il budget quantum-ready tiene conto della coordinata aggiuntiva
  dell'encoding stereografico. Le anteprime di memoria, dimensione e qubit usano
  prudenzialmente il candidato più grande.

## Novità della versione 4.9.0

- L'interfaccia è interamente bilingue. Parte in italiano e le due bandiere in
  alto a destra permettono di passare in qualsiasi momento all'inglese e viceversa.
- Il cambio lingua copre sezioni, schede, finestre espandibili, controlli, messaggi
  dinamici, tabelle, diagnostica, provider quantistici e file CSV/SVG esportati.
- Dataset, parametri selezionati e risultati del calcolo restano invariati durante
  il cambio lingua: la traduzione è applicata soltanto alla presentazione.
- L'introduzione usa ora una terminologia pubblica e autonoma, senza annotazioni
  redazionali riferite al paper.

## Novità della versione 4.8.0

- Il tema chiaro è ora definito centralmente in `.streamlit/config.toml` e
  protetto da fallback CSS. Questo elimina il caso osservato su alcuni smartphone
  in cui Streamlit caricava testo chiaro da un tema scuro sopra lo sfondo bianco
  dell'app, rendendo etichette e sezioni apparentemente invisibili.
- L'impaginazione è responsiva: le colonne si dispongono su due righe nei tablet
  e in una sola colonna sui telefoni; metriche, pulsanti, selettori e tab possono
  andare a capo senza essere tagliati.
- Tabelle e diagrammi restano contenuti nella larghezza disponibile. Il circuito
  SVG mantiene il proprio rapporto d'aspetto e i controlli hanno dimensioni più
  adatte all'interazione touch.
- Le regole desktop rimangono invariate sopra i breakpoint responsive; nessuna
  modifica è stata apportata a dataset, classificatori o circuiti quantistici.

## Novità della versione 4.7.0

- Con **Tutte le feature originali** la classificazione non viene più bloccata
  quando le matrici esplicite diventano troppo grandi. Il k-PGM viene sempre
  calcolato direttamente; c-PGM e r-PGM vengono materializzati separatamente se
  sicuri, altrimenti sono valutati tramite l'identità esatta delle Gram matrix
  `K(x,z) = <x,z>**c`.
- La tabella dei risultati distingue le esecuzioni indipendenti dalle formulazioni
  equivalenti via kernel. Per queste ultime tempi e memoria osservati non vengono
  attribuiti artificialmente: sono mostrati come non disponibili/non materializzati.
- Se il circuito è troppo grande, restano disponibili accuratezza, matrice di
  confusione, conteggio corrette/errate, dettaglio di ogni campione e CSV delle
  predizioni. La modalità automatica quantum-ready rimane la scelta necessaria
  quando si desidera anche materializzare ed eseguire il circuito.

## Novità della versione 4.6.0

- La modalità predefinita **Automatica quantum-ready** conserva tutte le feature
  quando possibile e, soltanto quando necessario, applica una PCA addestrata sul
  solo training set. Tutti i dataset del catalogo e tutti i valori `c=1,...,8`
  restano così calcolabili con c-PGM, k-PGM, r-PGM e circuito quantistico.
- Il criterio automatico sceglie il massimo numero di feature che mantiene
  `d**c <= 512` e il circuito entro 7 qubit. L'interfaccia mostra sempre feature
  originali, feature utilizzate e varianza PCA conservata.
- Il limite della matrice unitaria esatta passa da 8 a 9 qubit: una matrice
  `512 x 512` da 4 MiB non viene più bloccata. La sintesi automatica resta
  isolata e limitata a 7 qubit per evitare arresti del server.
- Il budget RAM di default è 8 GiB, ma viene esplicitamente presentato come limite
  di sicurezza: non crea memoria fisica aggiuntiva sul computer o sul cloud.

## Novità della versione 4.5.0

- Per ogni campione eseguito su Qiskit Aer, simulatore cloud o QPU, l'app prova
  automaticamente i livelli di ottimizzazione 1, 2 e 3 sul circuito completo,
  inclusa la preparazione dello stato.
- Vengono ammessi all'esecuzione soltanto i candidati certificati equivalenti a
  `U_PGM`; tra questi viene scelto quello con meno gate entangling, poi minore
  profondità e infine meno porte totali.
- L'interfaccia mostra il livello selezionato e un confronto trasparente dei tre
  tentativi. Se nessuno supera la certificazione, simulazione e invio remoto
  restano disabilitati.

## Novità della versione 4.4.1

- La matrice dell'isometria viene trasferita al processo isolato in formato
  NumPy e la porta `Isometry` viene costruita direttamente nel worker. Questo
  evita l'incompatibilità di deserializzazione QPY che poteva produrre
  `Isometry.__init__() missing ... num_ancillas_zero ... num_ancillas_dirty`.
- QPY viene usato per il circuito ottimizzato soltanto dopo la decomposizione
  nella base standard `rz/sx/x/cx`; il confronto con l'unitaria PGM originale
  e il certificato numerico di equivalenza restano invariati.

## Novità della versione 4.4.0

- La sezione **Ottimizzazione certificata** sintetizza direttamente l'isometria
  di Naimark, confronta tre livelli del transpiler e seleziona il circuito con
  meno porte entangling, poi minore profondità e minore numero totale di porte.
- Il circuito ottimizzato viene accettato soltanto se l'errore operatoriale,
  calcolato sull'intero sottospazio degli ingressi con `out=0`, non supera
  `1e-9`. La verifica è quindi più forte di un controllo sul solo test set.
- L'interfaccia confronta porte totali, CX, profondità, riduzione percentuale,
  errore massimo e fedeltà, con export QPY e diagramma completo quando leggibile.
- Anche i circuiti eseguiti su Aer e hardware remoto usano l'isometria; il
  preflight remoto ripete la certificazione prima di abilitare l'invio.

- In **Classificazione test** la corrispondenza tra bitstring misurata e classe è
  nuovamente visibile in primo piano, per esempio `000 → classe 1`.
- In **Risultato di ogni campione** è presente una colonna *Lettura rapida* che
  traduce esito, confidenza e margine in una breve frase.
- La scoperta LRZ usa il filtro per le risorse online e non si interrompe più se
  un singolo backend espone metadati `Target` temporaneamente non disponibili.
- La scheda **Esecuzione quantistica** permette ora di configurare numero di shot,
  seed, livello di ottimizzazione, rumore, provider e dispositivo.
- Sono disponibili Qiskit Aer locale, IonQ Cloud, IBM Quantum e Amazon Braket,
  oltre a LRZ/MQSS e al campionatore PGM ideale locale.
- Le credenziali possono essere caricate automaticamente da variabili d'ambiente
  o da `.streamlit/secrets.toml`, senza inserirle nel codice o negli export.

## Avvio

Il confronto locale richiede Python 3.10 o successivo. Per usare sia Amazon Braket
sia LRZ/MQSS è raccomandato Python 3.11, 3.12 o 3.13.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Su macOS, dopo la prima installazione, si può anche fare doppio clic su
`Avvia_PGM_Lab.command`. Il launcher cerca prima `.venv`, poi l'ambiente Conda
`pgm-lab`, imposta i limiti di thread che evitano crash delle librerie numeriche e
avvia Streamlit con `faulthandler`. Se macOS blocca il primo avvio, usare tasto
destro → **Apri** una sola volta.

Il `requirements.txt` principale include le versioni compatibili e bloccate di
LRZ, Amazon AWS, Qiskit Aer, IBM Quantum e IonQ. I file separati restano utili
per installare o riparare un solo provider su macOS tramite
`Installa_Provider_Quantistici.command`:

```bash
python -m pip install -r requirements-simulators.txt
python -m pip install -r requirements-lrz.txt
python -m pip install -r requirements-aws.txt
python -m pip install -r requirements-ionq.txt
python -m pip install -r requirements-ibm.txt
```

Amazon Braket include dipendenze numeriche compilate. Se `pip` mostra
`Failed building wheel for llvmlite`, non tentare di compilare LLVM: seguire
`INSTALLAZIONE_PROVIDER_MAC.md` o usare lo script guidato, che installa prima i
binari Conda compatibili. `requirements-hardware.txt` resta disponibile per
l'installazione cumulativa su sistemi gia compatibili.

Il vincolo `joblib>=1.4,<1.6` risolve inoltre la sovrapposizione tra
`cloudpickle 2.2.1`, richiesto dal simulatore Braket 1.40.x, e `joblib 1.6+`,
senza violare il requisito `joblib>=1.4` di scikit-learn.

Il primo `pip install` scarica anche PyTorch, richiesto dai classificatori qunica,
e può richiedere alcuni minuti.

Haberman, Balance Scale, Ecoli e Glass richiedono una connessione al primo
caricamento da OpenML e usano poi la cache di scikit-learn. Iris e Wine sono
caricati dalle copie pubbliche UCI incluse direttamente in scikit-learn.

## Dataset personali

L'expander **Carica un dataset personale**, nella barra laterale, accetta un file alla volta e lo rende
disponibile nello stesso catalogo dei dataset pubblici. Sono supportati CSV,
TSV/TXT e XLSX; per Excel viene letta la prima scheda. I limiti applicativi sono
25 MB, 50.000 righe, 500 colonne, 2-50 classi, almeno 3 campioni per classe e
almeno 10 campioni validi complessivi.

L'utente conferma la colonna target e le feature numeriche. Le colonne testuali,
vuote o costanti sono escluse; gli identificativi numerici probabili sono
deselezionati ma restano disponibili. Le righe senza target vengono rimosse. I
valori mancanti delle feature restano invece nel dataset e vengono imputati con
statistiche apprese esclusivamente sul training set di ciascuno split.

Il file, il parsing, i risultati PGM, i benchmark e il circuito derivato non
vengono inseriti nelle cache condivise di Streamlit. Restano nella sessione
corrente; il pulsante di rimozione elimina il dataset e i risultati collegati. Un
dataset personale si confronta con più classificatori standard dalla pagina
**Confronto classificatori**, come i dataset del catalogo.

## Guide PDF bilingui

I file distribuiti in `assets/guides/` sono scaricabili dalla pagina **Guida e
teoria** e sono selezionati automaticamente dalla lingua dell'interfaccia. Per
rigenerarli dopo una modifica sostanziale serve `reportlab`:

```bash
python -m pip install reportlab
python scripts/generate_user_guides.py assets/guides
```

Il generatore aggiorna nello stesso passaggio i due PDF e
`guide_manifest.json`. `APP_VERSION`, la versione nel generatore e quella nel
manifest devono coincidere; `tests/test_user_guides.py` interrompe la verifica se
una futura release dimentica questo aggiornamento.

## Scelte numeriche esplicite

Il paper dei classificatori PGM assume che i dati siano già codificati come
vettori unitari. L'app applica, senza leakage dal test set:

1. split stratificato;
2. selezione dell'encoding sul solo training set mediante 3-fold stratificata
   (oppure holdout stratificato per i casi più grandi);
3. in ogni fold interno: imputazione mediana, eventuale standardizzazione/PCA e
   min-max `[0.001, 1]`, tutti appresi soltanto sulla porzione di fit;
4. confronto tra:
   - **encoding in ampiezza standard**, ottenuto con normalizzazione L2;
   - **encoding stereografico**, che trasforma `x` in
     `(2 t x, ||t x||² - 1) / (||t x||² + 1)` e prova
     `t ∈ {0.1, 0.2, 0.5, 1, 2}`;
5. scelta dello stereografico soltanto se il suo miglior risultato supera la
   baseline di oltre `0.005`; altrimenti prevale la baseline;
6. nuovo fit del preprocessing selezionato sull'intero training set e una sola
   trasformazione finale del test set.

L'estremo positivo `0.001` evita il vettore nullo senza aggiungere una feature.
La mappa stereografica aggiunge invece esattamente una coordinata ed è già a norma
unitaria. L'interfaccia distingue dimensione grezza, feature dopo l'eventuale PCA
e dimensione codificata `d` effettivamente usata dalle tre PGM e dal circuito.

Per i prior di classe sono disponibili due opzioni:

- **uniformi**, `p_j = 1/l`, impostazione predefinita coerente con l'Eq. (4);
- **empirici**, `p_j = n_j/N`.

In entrambi i casi il codice assegna a ciascun campione il peso
`alpha_i = p_(y_i) / n_(y_i)`. Il k-PGM usa il Gram pesato
`diag(sqrt(alpha)) K diag(sqrt(alpha))`: in questo modo l'equivalenza resta esatta
anche con classi sbilanciate e prior uniformi.

I tre metodi e il circuito quantistico condividono la stessa soglia assoluta `tol`
sugli autovalori di σ (traccia 1, default `1e-10` come nell'articolo): sono
trattenute le direzioni con `λ > tol`, e il proiettore sulle altre, ottenuto dalla
stessa maschera, completa il POVM con `P_ker / l`. Le predizioni usano inoltre la
stessa regola deterministica per i pareggi numerici.

## Complessita riportate

Con `D = d**c`, `S = comb(d+c-1, c)` (`d_sym`), `N` campioni di training, `l`
classi e `r` rank numerico del Gram `G^c` (prima del run stimato con `min(N, S)`),
le formule seguono la versione dell'articolo usata dall'app:

| Metodo | Training tempo | Training memoria | Predizione tempo | Predizione memoria |
|---|---:|---:|---:|---:|
| c-PGM | `O(max(N D^2, l D^3))` | `O(N D^2)` | `O(l D^2)` | `O(l D^2)` |
| k-PGM | `O(d N^2 + N^3)` | `O(N^2 + N d)` | `O(N(d + r))` | `O(N(d + r))` |
| k-PGM con feature esplicite | `O(N d S + N S^2)` | `O(N S + N d)` | `O(N(d + r))` | `O(N(d + r))` |
| r-PGM | `O(max(N S^2, l S^3))` | `O(N S^2)` | `O(l S^2)` | `O(l S^2)` |

Le stime di memoria dell'interfaccia seguono il modello del paper e assumono
`float64`. I tempi cronometrici, invece, riguardano questa implementazione NumPy,
che sfrutta il supporto spettrale e non memorizza una matrice densità per campione.
Per questo motivo tempo osservato, stato del modello e bound didattici non devono
essere interpretati come la stessa quantita.

Nella predizione della k-PGM, `O(N d)` è il costo del vettore kernel di un nuovo
campione e `O(N r)` quello della successiva applicazione spettrale.

Per il solo confronto classico, il termine comune `P_ker(sigma)/l` può essere omesso:
aggiunge lo stesso valore a tutti gli score e non cambia la classe scelta. Per il
circuito quantistico, invece, il codice lo reinserisce esplicitamente, ottenendo una
POVM completa con `sum_j F_j = I`.

## Circuito quantistico della PGM

L'app usa la rappresentazione r-PGM, perché è equivalente a c-PGM e k-PGM ma vive
nel sottospazio simmetrico minimo di dimensione
`S = comb(d+c-1, c)`. Il vettore codificato è inserito nei primi `S` stati di un
registro di `ceil(log2(S))` qubit; le ampiezze di padding sono nulle.

Partendo dagli effetti completi `F_j`, il codice costruisce l'isometria canonica

```text
V|psi> = sum_j |j>_out tensor sqrt(F_j)|psi>_sys
```

e la completa numericamente a una matrice unitaria `U_PGM`. Misurando il registro
`out` si ottiene quindi
`Pr(j|psi) = <psi|F_j|psi>`. Se il numero di classi non è una potenza di due, gli
esiti binari aggiuntivi hanno probabilità teorica zero. La dilatazione unitaria non
è unica: il completamento scelto può cambiare, mentre le probabilità sui dati con
il registro `out` inizializzato a zero restano le stesse.

Nell'interfaccia sono disponibili:

- il diagramma logico con il blocco unitario esatto `U_PGM`;
- confusion matrix assoluta e percentuale;
- classificazioni corrette/errate campione per campione, con frase interpretativa;
- mappa sempre visibile fra bitstring del registro di uscita e classe;
- probabilità teoriche, probabilità circuitali, confidenza e margine;
- i residui numerici di completezza, isometria, unitarietà e regola di Born;
- il confronto tra le predizioni del circuito e quelle di r-PGM;
- il download del diagramma SVG, del circuito QPY e delle matrici NPZ;
- fino a 8 qubit, una sintesi isolata nella base generica `rz`, `sx`, `x`, `cx`;
- l'ottimizzazione isometrica con confronto originale/ottimizzato e certificato
  di equivalenza sull'intero sottospazio PGM;
- il circuito completo su più righe fino a 5.000 porte e, oltre tale soglia, il
  conteggio esatto delle porte oppure un limite superiore prudenziale.

La sintesi Qiskit viene eseguita in un processo figlio con timeout e thread numerici
limitati. Un eventuale errore nativo del transpiler non può quindi terminare il
server Streamlit: l'app mostra l'errore e conserva training e risultati.

La matrice di un'unitaria generica occupa memoria esponenziale. Per questo la
materializzazione esatta è limitata a 10 qubit totali. Oltre tale soglia l'app mostra
lo schema dimensionato e la memoria richiesta, ma non alloca la matrice. Se il
circuito supera il proprio preflight mentre il backend classico k-PGM/r-PGM resta
sicuro, la classificazione rimane disponibile con tutte le feature; per ottenere
anche il circuito esatto, l'utente può ridurre le copie oppure richiedere
esplicitamente una PCA manuale. L'interfaccia calcola e mostra il massimo numero
di componenti compatibile senza applicare alcuna riduzione automatica.

Il circuito logico mostrato implementa la **misura PGM** e assume che lo stato test
sia già preparato nel registro `sys`. Prima di un'esecuzione su simulatore remoto o
hardware, l'app genera un secondo circuito che include esplicitamente la state
preparation del campione selezionato e ripete la sintesi completa nel preflight.

Il diagramma è prodotto come SVG direttamente dal browser. Questa scelta evita le
dipendenze grafiche native Matplotlib/Pillow, che su alcune versioni macOS possono
causare un arresto anomalo del processo Streamlit, senza modificare il circuito
Qiskit o la matrice `U_PGM`.

## Simulatori e hardware reale

La scheda **Esecuzione quantistica** separa esplicitamente:

- campionatore PGM ideale locale, senza account né costo;
- Qiskit Aer locale, ideale o con rumore depolarizzante e di lettura;
- simulatore IonQ Cloud, ideale o con modello di rumore selezionabile;
- simulatori gestiti Amazon Braket;
- risorse LRZ restituite dinamicamente dal Munich Quantum Software Stack;
- QPU IBM Quantum, IonQ e Amazon Braket.

Per tutte le modalità sono configurabili gli shot. Quando pertinenti, sono
disponibili anche seed, livello di ottimizzazione del transpiler, metodo numerico,
modello di rumore, regione, profilo e dispositivo. I backend cloud vengono scoperti
dinamicamente in base alle autorizzazioni dell'account: nomi, disponibilità e code
non sono incorporati nel codice.

Si esegue inizialmente un campione test alla volta. Prima dell'invio sono mostrati
qubit, profondità, gate count e circuito completo quando leggibile. L'invio remoto
rimane disabilitato fino al completamento del preflight e a una conferma esplicita.
Il job è asincrono: l'app conserva job ID e oggetto del job nella sola sessione
corrente e offre pulsanti separati per stato, risultato e annullamento.

### LRZ Quantum

L'integrazione usa il pacchetto ufficiale `mqss-qiskit`, non il provider MQP
deprecato. Il token viene creato nel
[Munich Quantum Portal](https://portal.quantum.lrz.de/) e può essere incollato in
un campo password oppure caricato localmente da `LRZ_MQSS_TOKEN` o da Streamlit
Secrets. Non viene inserito nei circuiti, nei CSV, nei QPY, negli NPZ o nei log
dell'app. I backend non sono hard-coded: la ricerca usa
`MQSSQiskitAdapter.backends(online=True)` per mostrare, per impostazione
predefinita, solo le risorse online autorizzate.

La lettura dei metadati è isolata backend per backend. Se una risorsa, per esempio
MUNIQC-Atoms20, è elencata ma il relativo `Target` Qiskit non è disponibile, la
scoperta continua e può comunque mostrare una risorsa operativa come EQE1. Il
numero di qubit viene indicato come non disponibile soltanto per la risorsa che ha
restituito l'errore.

Eviden Qaptiva non viene presentato come backend MQSS: LRZ lo espone tramite un
flusso VPN/SSH/HPC separato. La relativa integrazione richiederebbe una modalità HPC
dedicata e credenziali infrastrutturali diverse.

Documentazione:

- [MQSS Qiskit Adapter](https://munich-quantum-software-stack.github.io/MQSS-Interfaces/qiskit/user_guide/getting_started/)
- [LRZ Quantum Computing](https://www.lrz.de/en/technologies/quantum-computing)

### Qiskit Aer

Qiskit Aer esegue localmente il circuito completo, inclusa la preparazione dello
stato del campione. Sono selezionabili i metodi `automatic`, `statevector`,
`density_matrix` e `matrix_product_state`. Il modello didattico di rumore permette
di impostare separatamente errore depolarizzante a uno e due qubit ed errore di
lettura. Questa modalità non usa token né servizi esterni.

### IonQ Quantum Cloud

Il provider `qiskit-ionq` espone il simulatore cloud e le QPU autorizzate per la API
key. Il simulatore può essere ideale o usare un modello di rumore IonQ, per esempio
`forte-1` o `forte-enterprise-1`. Poiché il simulatore ideale può restituire
probabilità anziché conteggi interi, l'app le converte in conteggi coerenti con il
numero di shot richiesto per mantenere uniforme la lettura dei risultati.

La chiave può essere fornita tramite `QISKIT_IONQ_API_TOKEN`, `IONQ_API_KEY`,
`IONQ_API_TOKEN` o Streamlit Secrets.

Documentazione:

- [Qiskit IonQ Provider](https://qiskit-community.github.io/qiskit-ionq/)
- [IonQ simulation with noise models](https://docs.ionq.com/features/simulation-with-noise-models)

### IBM Quantum

L'integrazione usa `qiskit-ibm-runtime`, scopre soltanto QPU operative con qubit
sufficienti e ordina l'elenco privilegiando le code più brevi quando il dato è
disponibile. L'invio avviene con `SamplerV2`; il risultato viene letto dal registro
classico del circuito e convertito nella stessa tabella usata dagli altri provider.

Token e CRN dell'istanza possono essere caricati da `QISKIT_IBM_TOKEN` e
`QISKIT_IBM_INSTANCE`, oppure da un account IBM già salvato localmente.

Documentazione:

- [IBM Quantum Runtime service](https://quantum.cloud.ibm.com/docs/api/qiskit-ibm-runtime/qiskit-runtime-service)
- [IBM Quantum SamplerV2](https://quantum.cloud.ibm.com/docs/en/api/qiskit-ibm-runtime/sampler-v2)

### Amazon Braket

Amazon Braket non usa un singolo token. Per evitare di raccogliere Access Key e
Secret Key, l'app legge esclusivamente profili AWS locali. La configurazione
raccomandata usa IAM Identity Center/SSO:

```bash
aws configure sso --profile pgm-braket
aws sso login --profile pgm-braket
```

L'interfaccia permette quindi di scegliere profilo e regione, verifica l'identità
con STS e scopre dinamicamente simulatori o QPU online. Prezzi e nomi non sono
hard-coded. Prima di inviare una task a una risorsa AWS è obbligatoria una conferma
esplicita dei possibili costi.

Documentazione:

- [AWS CLI e IAM Identity Center](https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-sso.html)
- [Amazon Braket e profili boto3](https://docs.aws.amazon.com/braket/latest/developerguide/braket-using-boto3-profiles.html)
- [Dispositivi Amazon Braket](https://docs.aws.amazon.com/braket/latest/developerguide/braket-devices.html)
- [Prezzi e limiti di spesa](https://docs.aws.amazon.com/braket/latest/developerguide/braket-pricing.html)

## Credenziali e token

Nessun token è incorporato nel pacchetto. Per ottenere il riempimento automatico
dei campi password su macOS, fare doppio clic su
`Configura_Credenziali.command`. Lo script richiede i valori senza mostrarli a
schermo e crea localmente `.streamlit/secrets.toml` con permessi restrittivi. Se il
file esiste già, un campo lasciato vuoto conserva il valore precedente; inserendo
`-` il valore di quel provider viene rimosso.

In alternativa, copiare `.streamlit/secrets.toml.example` come
`.streamlit/secrets.toml` e inserire credenziali nuove, oppure esportare le relative
variabili d'ambiente. Il file reale `secrets.toml` è escluso da `.gitignore` e non
deve essere inserito in archivi da condividere.

Se un token è stato incollato in chat, email, ticket o documenti condivisi, va
revocato e rigenerato prima dell'uso. Il pacchetto distribuito contiene soltanto
segnaposto.

## Protezione da configurazioni ingestibili

Il c-PGM esplicito cresce molto rapidamente. Prima di abilitarne la
materializzazione, l'app stima le principali allocazioni NumPy e controlla sia il
budget RAM scelto sia la dimensione della diagonalizzazione densa. L'app sceglie
tra r-PGM, k-PGM con feature esplicite e k-PGM denso senza eliminare feature
automaticamente. Se anche il backend
meno oneroso supera il limite, il run viene bloccato prima dell'allocazione e
l'utente può ridurre `c`, usare una macchina realmente più capiente oppure
richiedere manualmente una PCA. Il budget RAM non viene usato per promettere
risorse che il server non possiede.

## Test

Con le dipendenze di `requirements.txt` installate:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

In alternativa, senza pytest:

```bash
python -m unittest discover -s tests
```

`pytest.ini` disattiva il plugin pytest registrato da `qiskit-aqt-provider`, che
richiederebbe `pytest-httpx` e non serve ai test dell'app. Non è quindi più
necessario `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, che resta comunque compatibile.

I test verificano:

- identità delle Gram matrix delle mappe tensoriale, simmetrica e kernel;
- uguaglianza degli score e delle predizioni dei tre classificatori per prior
  uniformi ed empirici;
- disponibilità della classificazione scalabile con tutte le feature anche quando
  una o entrambe le rappresentazioni primali non vengono materializzate;
- sostituzione numerica delle formule di complessità;
- funzionamento del limite preventivo sulle risorse;
- positività e completezza della POVM quantistica;
- unitarietà della dilatazione di Naimark;
- identità tra probabilità circuitali e regola di Born;
- identità tra le predizioni del circuito e quelle di r-PGM;
- confusion matrix e dettaglio corretto/errato;
- frasi interpretative campione per campione e mappa bitstring-classe;
- simulazione locale a shot e distanza dalla teoria;
- tolleranza LRZ a un backend con `Target` non disponibile;
- lettura dei risultati IBM Sampler V2 e conversione delle probabilità cloud;
- limiti di gate, SVG nativo e worker di transpilation isolato quando Qiskit è
  disponibile;
- coerenza del circuito con `RcPGM.predict_proba` di qunica per diverse soglie;
- regressione su iris con prior uniformi ed empirici;
- scelta del backend e condizioni dell'articolo;
- barra laterale, quattro pagine, schede dei risultati, stile del mockup e
  traduzioni inglesi;
- allineamento delle guide PDF alla versione e al layout dell'app.
