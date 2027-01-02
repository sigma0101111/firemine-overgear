<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/banner-dark.svg">
    <img src="docs/images/banner-light.svg" width="100%" alt="firemine, con overgear: il nome scavato nella roccia di una miniera. Il pozzo scende nella memoria della scheda, nella RAM e nel disco NVMe; la ruota in cima è overgear.">
  </picture>
</p>

<h1 align="center">Modelli grandi su una sola scheda AMD</h1>

<p align="center">
Modelli di linguaggio, di immagini e di video sulla Radeon del tuo PC. firemine misura ogni motore che può eseguire un modello e tiene il più veloce.
<b>overgear</b>, al suo interno, prende un modello dal suo nome e ci lavora per ore, con prove misurate, finché nessuna prova lo rende più veloce.
</p>

<p align="center">
  <a href="#prima-di-tutto"><img src="docs/images/plate-linux.svg" height="24" alt="Linux"></a>
  <a href="#che-cosa-serve"><img src="docs/images/plate-card.svg" height="24" alt="AMD Radeon: ROCm e Vulkan"></a>
  <a href="#prima-di-tutto"><img src="docs/images/plate-tested.svg" height="24" alt="Provato su: RX 7900 XTX"></a>
  <a href="#come-funziona"><img src="docs/images/plate-python.svg" height="24" alt="Python: solo la libreria standard"></a>
  <a href="#licenza-e-ringraziamenti"><img src="docs/images/plate-licence.svg" height="24" alt="Codice leggibile da tutti: uso non commerciale"></a>
</p>

<p align="center">
  <a href="#provalo-sulla-tua-scheda">Provalo</a> ·
  <a href="#installazione-con-rocm">Installazione</a> ·
  <a href="#primo-avvio">Primo avvio</a> ·
  <a href="#un-modello-installato-da-overgear">overgear</a> ·
  <a href="#velocità-misurate">Velocità</a> ·
  <a href="docs/README.md">Documenti</a> ·
  <a href="#licenza-e-ringraziamenti">Licenza</a> ·
  <a href="README.md">In English</a>, il testo di riferimento
</p>

---

**Un modello da 55 GB su una scheda da 24 GB.** Mistral 5 Nano, 95 miliardi di parametri, con un contesto di 1.048.576 token, scrive prosa a 111 token al
secondo e codice a 196 ([come è stato misurato](docs/amd-rdna3.md#nano-the-columns-that-are-multiplied-by-zero-are-not-read-2027-01-02)).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/speeds-it-dark.svg">
    <img src="docs/images/speeds-it-light.svg" width="720" alt="Token al secondo mentre scrive, prosa e codice. Mistral 5 Nano 111 e 196, Qwen4-35B-A3B 106 e 134, Qwen3.8-Flash-Next 86 e 149, DeepSeek-V4.1-Flash 12 e 12, Muse Glimmer 1.5 86 e 114, Qwen3.5-4B 146,5 e 146,1.">
  </picture>
</p>
<p align="center"><sub>Un solo PC: Radeon RX 7900 XTX, Ryzen 9 9950X, 64 GB di RAM. Ogni cifra con la sua fonte: <a href="#velocità-misurate">la tabella</a>.</sub></p>

**Hai un'altra Radeon?** Con questa versione nessun'altra scheda è stata misurata. Le più cercate sono **RX 7900 XT, RX 9070 XT, RX 7800 XT e RX 6800**
([che cosa si sa di ogni scheda](docs/cards.md)). [Provalo sulla tua](#provalo-sulla-tua-scheda): senza ROCm, con un modello piccolo e, alla fine, un testo che puoi
mandarci.

## Gli dai un nome

<p align="center">
  <img src="docs/images/replay-it.svg" width="720" alt="Un terminale. Il comando scripts/overgear upgrade &quot;Muse Glimmer 1.5&quot; trova il modello, sceglie un file di 16,9 GB con un contesto di 1.048.576 token, parte da 79,1 token al secondo, trova un avvio più veloce del 15,8 %, controlla le risposte e lo installa.">
</p>
<p align="center"><sub>Una replica accorciata, non una registrazione: le righe sono quelle del programma e le cifre quelle della
<a href="overgear/recipes/muse-glimmer--llama-vulkan--vram.json">campagna registrata di Muse Glimmer 1.5</a>; il 15,8&nbsp;% è sulle sessioni di programmazione. Il lavoro vero dura ore.</sub></p>

## Lo comandi da una pagina

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/control-center-dark.png">
    <img src="docs/images/control-center-light.png" width="100%" alt="Il Centro di controllo: il motore acceso, il modello da avviare e quattro indicatori della scheda: memoria, utilizzo, temperatura, consumo.">
  </picture>
</p>
<p align="center"><sub>Il Centro di controllo, con dati di esempio.</sub></p>

<details>
<summary>La pagina dei modelli: aggiungine uno dal nome, e guarda quale motore è stato scelto e perché</summary>
<br>
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/models-dark.png">
    <img src="docs/images/models-light.png" width="100%" alt="La pagina dei modelli: un campo per il nome di un modello nuovo, uno per il percorso di un file, e un modello il cui motore scelto è llama.cpp con Vulkan, misurato a 147 token al secondo contro 106 con HIP.">
  </picture>
</p>
<p align="center"><sub>Dati di esempio. Le due velocità sono quelle misurate di Qwen3.5-4B, sul testo della calibrazione del launcher.</sub></p>
</details>

## Come funziona

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/section-it-dark.svg">
    <img src="docs/images/section-it-light.svg" width="720" alt="Una sezione della miniera. Un nome scende a overgear, che trova il file, cambia una cosa alla volta e tiene ciò che è più veloce e supera i controlli. Un file va al launcher, che legge che cos'è, misura ogni motore che lo può eseguire qui e avvia il più veloce. Sotto ci sono i motori e la memoria: scheda, RAM, disco NVMe. I tuoi programmi raggiungono il launcher su /v1.">
  </picture>
</p>

`/v1` è un'API che i programmi fatti per OpenAI sanno usare. firemine non ha una chat sua.

<details>
<summary>Che cosa contiene il repository</summary>

| Parte | Dove | Che cosa fa |
|---|---|---|
| Launcher e Centro di controllo | `firemine/`, `scripts/firemine` | registra i modelli, decide quale motore può eseguire ognuno, li misura una volta, avvia e sorveglia il motore, offre la pagina web e l'API `/v1`. Python, solo la libreria standard |
| overgear | `overgear/`, `scripts/overgear` | porta un modello alla velocità massima con campagne misurate: il vecchio contro il nuovo, uno dopo l'altro, con regole fissate prima. Con o senza un agente AI ([da qui](overgear/docs/README.md)) |
| llama.cpp, tre versioni | `scripts/build-llama*.sh`, `scripts/llama*-patches` | esegue la maggior parte dei file GGUF, con Vulkan o HIP, con le patch di firemine per RDNA3 |
| Strata, tre versioni | `scripts/build-strata*.sh`, `scripts/strata*-patches`, `engines/strata` | esegue modelli MoE più grandi della memoria della scheda: Qwen3.8-Flash-Next, Inkling-2-Mini, Qwen4-35B-A3B a 8 bit, Mistral 5 Nano |
| ComfyUI | `scripts/build-comfyui.sh` | immagini (FLUX.2 klein 4B, Qwen-Image-2.1) e clip (LTX-2.5 con audio, Wan2.2 TI2V-5B) |
| stable-diffusion.cpp | `scripts/build-sdcpp.sh` | clip con audio (MiniMax-H3, HyperFlow H3 Flash) |

Avvia anche Claude Code e [opencode](https://opencode.ai) su un modello locale (`scripts/firemine claude`, `scripts/firemine opencode`).

</details>

## Perché

- **Modelli più grandi della scheda.** Quello che non sta nella memoria della scheda resta nella RAM, e quello che non sta nemmeno lì viene letto dal disco mentre il modello risponde.
- **Misurato, non indovinato.** Il launcher prova i motori sul tuo PC. overgear tiene una modifica solo quando misura più veloce, il vecchio contro il nuovo, uno dopo l'altro.
- **Mostra i conti.** I documenti danno il metodo, le prove peggiori e le idee [provate per niente](docs/optimizations.md).
- **Gira sul tuo PC.** Il launcher risponde solo ai programmi dello stesso computer, a meno che tu imposti una chiave.

È per chi ha una Radeon recente e Linux, vuole modelli grandi in casa e ama sapere perché una cosa è veloce o lenta.

## Prima di tutto

- **Provato su una scheda sola**: una Radeon RX 7900 XTX (24 GB) con 64 GB di RAM, su CachyOS con ROCm 7.2.4. Una versione più vecchia ha girato su una Radeon AI
  PRO R9700. Gli script di compilazione accettano altre schede, ma lì sei tu il primo a provare ([la tabella delle schede](docs/cards.md)).
- **Solo Linux**, scritto per i sistemi basati su Arch. Niente NVIDIA, Intel o Windows. Una scheda alla volta.
- **Niente è già pronto**: i motori vengono scaricati dai loro progetti a un commit fisso, modificati con delle patch e compilati sul tuo PC.
- **I modelli non sono inclusi.** Li scarichi tu, e ognuno ha la sua licenza.
- **Due lingue**: i comandi del launcher e i documenti sono in inglese, la pagina web e overgear parlano italiano.
- È fatto per una persona sola e fidata sul proprio computer, non per un server ([SECURITY.md](SECURITY.md)).
- Il codice è leggibile e modificabile, ma non è "open source" ([sotto](#licenza-e-ringraziamenti)).

## Che cosa serve

| Parte | Che cosa serve |
|---|---|
| Scheda grafica | una scheda AMD con un driver Vulkan (Mesa RADV). Solo per la strada con ROCm ne serve una dell'[elenco di AMD](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html). Provato con 24 GB |
| RAM | 64 GB per i modelli grandi. A un modello che sta tutto nella scheda ne basta poca |
| Disco | senza ROCm meno di 1 GB per il primo motore; con ROCm circa 31 GB. Poi da 5 GB a più di 200 GB per ogni modello |
| Sistema | Linux con systemd, un compilatore C++, Python 3.10 o più recente; per la strada con ROCm anche ROCm 7.2 con HIP |
| Tempo | la compilazione dei motori e, per overgear, ore di scheda per ogni modello |

<details>
<summary>Il disco nei particolari</summary>
<br>

Senza ROCm: il sorgente di llama.cpp occupa circa 300 MB, la sua versione per Vulkan circa 400 MB, più una seconda copia di entrambi dopo il primo
aggiornamento, e gli header di Vulkan fino a 100 MB quando il sistema non li ha.

Con ROCm: ROCm occupa 29 GB, llama.cpp con le due versioni circa 1 GB, più una seconda copia dopo il primo aggiornamento. Tutti i motori di linguaggio insieme
occupano circa 7 GB, più una seconda copia di ognuno allo stesso modo. ComfyUI altri 17 GB. Un disco NVMe conta quando il modello non sta nella RAM.

</details>

## Provalo sulla tua scheda

La strada corta per avere una prima velocità misurata. Niente ROCm: llama.cpp viene compilato solo per Vulkan. Sul disco occupa circa 300 MB per il sorgente e
400 MB per la compilazione, più 4,5 GB per il modello.

I pacchetti qui sotto sono quelli di Arch e CachyOS. Su Debian, Ubuntu e Fedora firemine non è mai stato provato: lì installa tu `git`, `curl` e
`mesa-vulkan-drivers`, e `scripts/build-llama.sh` dice quali altri mancano ([l'elenco](docs/multi-engine.md#what-a-llamacpp-build-needs), in inglese).

```bash
# i pacchetti (Arch, CachyOS); base-devel porta il compilatore C++
sudo pacman -S --needed base-devel cmake ninja shaderc vulkan-radeon vulkan-headers spirv-headers python git

# firemine e il suo primo motore
git clone https://github.com/sigma0101111/firemine-overgear ~/firemine
cd ~/firemine
scripts/build-llama.sh --backend vulkan
# l'ultima riga è "Built: build-llama/vulkan/bin/llama-server"; gli avvisi (warning) del compilatore, prima, non fanno danno

# il modello; dopo un'interruzione la stessa riga riprende da dov'era
mkdir -p models
curl -fL -C - -o models/Qwen3.5-4B-Q8_0.gguf \
  https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q8_0.gguf

# il launcher; resta in questo terminale
scripts/firemine serve
```

In un secondo terminale:

```bash
cd ~/firemine

# registra il modello e ne scrive il nome, come qwen3-5-4b-q8-0-1a2b3c
scripts/firemine add models/Qwen3.5-4B-Q8_0.gguf

# lo misura, in token al secondo; al posto di <nome> scrivi il nome che ha dato `add`.
# Con un motore solo il launcher misura soltanto se glielo chiedi
scripts/firemine calibrate <nome>

# scrive la scheda, il PC e le misure in un testo da incollare; non ha dati personali, ma prima leggilo
scripts/firemine report
```

Da `git clone` alla velocità scritta da `calibrate` ci sono voluti 1 minuto e 40 secondi sul PC delle [velocità qui sotto](#velocità-misurate) (RX 7900 XTX, Ryzen 9
9950X) con quasi nient'altro in funzione, e 3 minuti e 40 secondi mentre altri programmi tenevano occupato il processore: una prova per ciascuno. È quasi tutta
compilazione: 86 secondi su 12 core, 111 su 6; un processore più vecchio ci mette di più. Non contano i pacchetti, che c'erano già, il download del modello e il tempo
per scrivere i comandi.

- **Il modello** è [Qwen3.5-4B](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) a 8 bit, con licenza Apache 2.0. Su una scheda da 8 GB il launcher
  gli assegna un contesto di 32.768 token, e da 12 GB in su uno di 65.536: è un calcolo, mai provato su quelle schede.
- **Per confrontare**: con questi stessi comandi la RX 7900 XTX ha scritto 149 token al secondo ([le misure](docs/cards.md#to-compare-with-a-report), in inglese). Era lo
  stesso modello nello stesso formato, in una versione modificata da altri perché non rifiuti le richieste. Con il processore occupato erano 138: misura mentre il PC non fa altro.
- **Se non parte**: `calibrate` dice come è finito il motore e dov'è il suo log, e quando manca il driver Vulkan dice quale pacchetto installare. Anche `report` scrive il
  guasto. Se la porta 8080 è di un altro programma lo dice `serve`: scrivi `export FIREMINE_PORT=8090` nei due terminali, riavvia, e metti 8090 nell'indirizzo qui sotto.
- **Leggi anche una risposta**: il comando qui sotto ne scrive una, tutta insieme quando è completa. Le patch di firemine, come sono oggi, hanno girato su una
  scheda sola, e un difetto può mostrarsi come testo sbagliato invece che come errore. Se ne vedi uno:
  [la prova dei calcoli della scheda](CONTRIBUTING.md#does-your-card-compute-correctly), in inglese.

  ```bash
  curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model": "<nome>", "messages": [{"role": "user", "content": "Elenca i pianeti, partendo dal Sole."}]}'
  ```

- **Mandaci il risultato**: incolla il testo di `report` nel [modulo "I tried it on my card"](https://github.com/sigma0101111/firemine-overgear/issues/new?template=card.yml).
  Un avvio fallito è utile quanto una velocità. Per mandarlo non serve accettare nessun accordo e non serve nessuna firma.

`scripts/firemine calibrate <nome> --force` misura di nuovo, dopo `scripts/firemine stop`, che ti ridà la scheda. Ctrl-C nel primo terminale chiude il launcher e il suo
motore. A parte i pacchetti, nel sistema non viene installato niente: per togliere tutto, cancella `~/firemine` (con dentro il modello), `~/.cache/firemine`,
`~/.config/firemine`, `~/.local/share/firemine` e `~/.local/state/firemine`.

## Installazione con ROCm

Il secondo passo, per i modelli grandi di Strata (Mistral 5 Nano e gli altri modelli MoE che non stanno nella scheda), per le immagini e le clip, e per la seconda
versione di llama.cpp (HIP), che il launcher confronta con quella per Vulkan. AMD supporta ROCm sulle schede del
[suo elenco](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html): la RX 6800, per esempio, non c'è.

I pacchetti (Arch, CachyOS) e il permesso di usare la scheda. Poi esci dalla sessione e rientra.

```bash
sudo pacman -S --needed rocm-hip-sdk rocminfo hipblas hipblaslt rocblas \
  base-devel cmake ninja shaderc vulkan-radeon vulkan-headers spirv-headers python git bubblewrap
sudo usermod -aG render,video "$USER"

# il nome della tua scheda: gfx1100 è una RX 7900 XTX
rocminfo | grep -m1 gfx
```

Il repository, se non ce l'hai già, e il primo motore, che basta per cominciare. Lo script scarica llama.cpp a un commit fisso, applica le patch e lo compila per
Vulkan e per HIP; quello che è già compilato resta. `--backend vulkan` compila solo quello, `--arch` nomina un'altra scheda per HIP. Dove ROCm manca, lo script
compila solo Vulkan e lo dice.

```bash
git clone https://github.com/sigma0101111/firemine-overgear ~/firemine
cd ~/firemine
scripts/build-llama.sh
```

`~/firemine` è la cartella che i servizi di sistema si aspettano; anche un'altra va bene. Nel sistema non viene installato niente. Oltre alla sua cartella,
firemine scrive solo in `~/.config/firemine`, `~/.local/share/firemine`, `~/.local/state/firemine` e `~/.cache/firemine`.

<details>
<summary>Gli altri motori, solo se vuoi quello che eseguono</summary>

| Vuoi | Esegui |
|---|---|
| Qwen4-35B-A3B a 8 bit | `scripts/build-strata-q4.sh`, poi `scripts/strata-q4-prep.sh <primo file del modello>` |
| Mistral 5 Nano | `scripts/build-strata-q4.sh` (ne usa l'ambiente Python), poi `scripts/build-strata-nemochonk.sh --tests`; `scripts/build-llama-next.sh` è la riserva |
| Inkling-2-Mini, Qwen3.8-Flash-Next | `scripts/build-strata.sh`, poi [il suo ambiente Python](engines/README.md#build); a Flash-Next serve anche [un pack](engines/README.md#prepare-a-model) |
| immagini, LTX-2.5 | `scripts/build-comfyui.sh`, poi `scripts/fetch-media-models.py` |
| MiniMax-H3, HyperFlow | `scripts/build-sdcpp.sh`, poi `scripts/fetch-media-models.py`. La loro licenza esclude interi paesi, tra cui quelli dell'Unione Europea: prima leggila |
| modelli il cui motore lo scrive overgear | `scripts/build-llama-fm.sh` |

</details>

## Primo avvio

```bash
# il Centro di controllo, su http://127.0.0.1:8080/
scripts/firemine serve

# in un altro terminale: che cos'è un file e quale motore lo esegue
scripts/firemine classify /percorso/modello.gguf

# lo registra; il file resta dov'è
scripts/firemine add /percorso/modello.gguf
```

Poi apri la pagina, scegli il modello e avvialo. Quando più di un motore lo può eseguire, il primo avvio li misura tutti, dura qualche minuto e tiene il più
veloce. Con un motore solo non misura niente finché non lo chiedi: `scripts/firemine calibrate <nome>`. Un avvio che non sta nella memoria viene rifiutato prima di
cominciare, e dice quanto manca.

Qualsiasi programma che parla l'API di OpenAI funziona all'indirizzo `http://127.0.0.1:8080/v1`, con il nome del modello che dà `scripts/firemine models`.
`/v1/messages` parla il formato di Anthropic.

Facoltativi: `scripts/firemine-open --install` mette un'icona nel menu, e [un servizio](docs/agent-guide.md#3-launcher-work) avvia il launcher con il PC.

## Un modello installato da overgear

```bash
# sceglie lui la quantizzazione e il contesto
scripts/overgear upgrade "<nome del modello>"

# oppure li scegli tu
scripts/overgear upgrade "<nome del modello>" --quant Q4_K_M --context 131072

# a che punto è
scripts/overgear upgrade --show

# ti ridà la scheda; `resume` riprende
scripts/overgear pause
```

Cerca su Hugging Face, dice che cosa scaricherebbe e quanto spazio resta, ti chiede quello che tocca a te decidere, prova ogni impostazione che ha senso e
finisce con il modello nel launcher al suo avvio più veloce e con le misure scritte.

- Ci vogliono ore, e intanto il PC non dovrebbe fare altro.
- Fa dei commit nella tua copia locale e non pubblica mai niente.
- Cerca prima un file "abliterated", a cui chi lo pubblica ha tolto i rifiuti del modello, e ti chiede il permesso prima di prenderne un altro.

[Come funziona](overgear/docs/README.md).

## Velocità misurate

Tutte su un solo PC: una Radeon RX 7900 XTX (24 GB), un Ryzen 9 9950X (16 core) e 64 GB di RAM. Una richiesta alla volta; token al secondo mentre scrive la
risposta, su testi che il motore non aveva mai visto. Ogni fonte dà il metodo, le prove e anche le peggiori.

**Un modello più grande della scheda dipende anche dal processore e dalla RAM.** Quello che non sta nella scheda resta nella RAM, e una parte la calcola il
processore. È il caso di Mistral 5 Nano, Qwen4-35B-A3B a 8 bit, Qwen3.8-Flash-Next e DeepSeek-V4.1-Flash, che legge anche dal disco; gli altri due stanno tutti
nella scheda. Questo processore ha le istruzioni AVX-512: con la [patch che le ha portate](scripts/strata-nemochonk-patches/0002-avx512-bf16-cpu-experts.patch) nel
motore di Nano, e che divide anche il lavoro in un altro modo, le richieste di codice sono state lette a 1.064 token al secondo invece di 564
([la tabella](docs/amd-rdna3.md#nano-faster-with-experts-in-ram-the-cards-share-and-the-cpus-2026-12-19)). Le misure dal 21 dicembre 2026 in poi
sono con la scheda limitata a 2.500 MHz e il processore a 4,3 GHz ([perché](docs/amd-rdna3.md#nano-faster-with-experts-in-ram-the-cards-share-and-the-cpus-2026-12-19)).

| Modello | Prosa | Codice | File | Contesto | Fonte |
|---|---|---|---|---|---|
| Mistral 5 Nano (95B MoE) | 111 | 196 | MXFP4_MOE, 55 GB | 1.048.576 | [patch 0010 e 0011](docs/amd-rdna3.md#nano-the-columns-that-are-multiplied-by-zero-are-not-read-2027-01-02) |
| Muse Glimmer 1.5 (30B denso) | 86 | 114 | Q4_K_M, 16,9 GB | 1.048.576 | [patch 0053](docs/amd-rdna3.md#llamacpp-patch-0053-a-weight-is-read-once-by-its-product-2026-12-30) |
| Qwen4-35B-A3B (MoE) | 106 | 134 (176 con DFlash2) | UD-Q8_K_XL | 524.288 | [dal launcher](docs/amd-rdna3.md#through-the-launcher-2026-12-05) |
| Qwen3.8-Flash-Next (MoE) | 86 | 149 | IQ3_XXS, 70,6 GiB | 524.288 | [decode](docs/amd-rdna3.md#decode-greedy) |
| Qwen3.5-4B | 146,5 | 146,1 | Q8_0, 4,5 GB | 262.144 | [modelli piccoli](docs/amd-rdna3.md#small-models-on-llamacpp-vulkan-2026-12-17-to-2026-12-30) |
| DeepSeek-V4.1-Flash (748B MoE) | 12 | 12 | UD-IQ1_S, letto da un disco NVMe | 524.288 | [lettura mentre la scheda calcola](docs/amd-rdna3.md#deepseek-v41-flash-ud-iq1_s-a-prompt-read-while-the-card-computes-2026-12-29) |

Un'immagine 1280x704 con FLUX.2 klein 4B richiede 3,3 s, una clip di 5 secondi con audio con LTX-2.5 circa 80 s, a motore già caldo
([fonte](docs/amd-rdna3.md#pictures-and-clips-comfyui-and-stable-diffusioncpp-2026-11-10)). Tutti i modelli, con il motore e la calibrazione del launcher:
[la tabella intera](docs/amd-rdna3.md#fastest-engine-per-model). Che cosa fa la differenza: [le impostazioni](docs/optimizations.md).

## Documenti e aiuto

- [Tutti i documenti](docs/README.md), in inglese, secondo quello che vuoi fare.
- **Una prova su un'altra Radeon è l'aiuto più grande**: a parte la versione più vecchia sulla R9700, nessun'altra scheda è stata misurata
  ([la tabella delle schede](docs/cards.md)). `scripts/firemine report` scrive il testo,
  [questo modulo](https://github.com/sigma0101111/firemine-overgear/issues/new?template=card.yml) lo riceve.
- Una domanda o un errore: [apri una segnalazione](https://github.com/sigma0101111/firemine-overgear/issues). Scrivi la scheda, il sistema, il file del modello e
  che cosa dice il log. Per un problema di sicurezza: [SECURITY.md](SECURITY.md).
- Per proporre una modifica: [CONTRIBUTING.md](CONTRIBUTING.md). Per orientarti nel codice: [la guida](docs/agent-guide.md). Le prove del launcher non hanno
  bisogno di una scheda grafica: `python3 -m unittest discover -s tests/launcher -t .`

## Licenza e ringraziamenti

Fatto da [sigma0101111](https://github.com/sigma0101111) con Claude, un agente di programmazione che ha scritto gran parte del codice.

Copyright (c) 2026 sigma0101111. Il codice di firemine e overgear è **leggibile da tutti, ma non è "open source"**.

| Vuoi | Puoi? |
|---|---|
| usarli, modificarli e condividerli per uno scopo non commerciale | sì, senza chiedere |
| condividere una versione che hai modificato | sì: lascia i nomi e il collegamento al progetto originale, e di' che è modificata |
| venderli o vendere servizi fatti con loro, o usarli per un lavoro pagato | chiedi prima, nella [pagina delle segnalazioni](https://github.com/sigma0101111/firemine-overgear/issues) |

I testi che contano sono la [PolyForm Noncommercial License 1.0.0](LICENSE) insieme alle [condizioni aggiuntive](docs/legal/ADDITIONAL-TERMS.md); in parole
semplici, in inglese: [docs/legal/README.md](docs/legal/README.md). Il progetto originale è a https://github.com/sigma0101111/firemine-overgear.

**I file di altri progetti** restano sotto le loro licenze: [THIRD_PARTY.md](THIRD_PARTY.md). firemine si regge sul lavoro di
[llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), [Strata](https://github.com/Niko1221/Strata) di Niko1221 (MIT),
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) (MIT) e [ComfyUI](https://github.com/comfyanonymous/ComfyUI) (GPL-3.0), che vengono
scaricati quando compili e non sono conservati qui. È nato come versione per AMD di [NInfer](https://github.com/Neroued/ninfer) (Apache-2.0), un motore che non contiene più.
