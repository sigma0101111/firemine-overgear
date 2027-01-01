"""The prompts make-mtp-vocab.py answers to learn which token ids a model writes. The mix follows the user's use:
Italian first, then English, code in many languages, agent-style work (opencode), reasoning. None of them is one of the
benchmark prompts (firemine/bench.py, the speed harnesses), so a benchmark measures the list on answers it was not
built from."""

ITALIAN = [
    "Racconta la storia della Repubblica di Venezia dalle origini alla caduta nel 1797.",
    "Spiega come funziona la fotosintesi a uno studente delle medie.",
    "Scrivi una ricetta dettagliata delle lasagne alla bolognese, con dosi per sei persone.",
    "Proponi un itinerario di cinque giorni in Sicilia per chi viaggia in treno.",
    "Che cos'è l'inflazione e perché le banche centrali alzano i tassi d'interesse?",
    "Spiega la differenza tra contratto a tempo determinato e indeterminato in Italia.",
    "Quali sono i benefici dell'attività fisica regolare per il cuore? Rispondi in modo divulgativo.",
    "Riassumi la trama dei Promessi Sposi in circa trecento parole.",
    "Scrivi un'email formale a un fornitore per contestare una fattura sbagliata.",
    "Scrivi una lettera di presentazione per una candidatura come sviluppatore software junior.",
    "Descrivi i pro e i contro dell'auto elettrica rispetto a quella a benzina.",
    "Scrivi una breve poesia sull'autunno in montagna.",
    "Scrivi un dialogo tra un cliente e un barista in una mattina di pioggia.",
    "Spiega a un bambino di otto anni perché il cielo è blu.",
    "Confronta tre modelli di smartphone di fascia media in una tabella e dai un consiglio.",
    "Prepara il piano di un progetto di ristrutturazione di una cucina, con fasi e costi indicativi.",
    "Scrivi il verbale di una riunione di condominio sulla manutenzione del tetto.",
    "Scrivi un annuncio di lavoro per un magazziniere a Bologna.",
    "Scrivi la descrizione di un prodotto per un e-commerce: una moka elettrica da sei tazze.",
    "Spiega il pensiero di Kant sulla ragion pura in modo semplice.",
    "Scrivi le domande frequenti per il sito di una palestra di quartiere.",
    "Scrivi il regolamento di un torneo di calcetto aziendale.",
    "Scrivi tre post per i social di una pizzeria che inaugura il forno a legna.",
    "Descrivi una passeggiata nel centro storico di Firenze come una guida turistica.",
    "Quali sono le cause principali della Prima guerra mondiale?",
    "Dammi consigli pratici per risparmiare sulla bolletta della luce in inverno.",
    "Scrivi la recensione di un romanzo giallo ambientato a Napoli, inventato da te.",
    "Spiega come si calcola il codice fiscale italiano.",
    "Come si prepara un colloquio di lavoro? Dammi una lista di consigli concreti.",
    "Scrivi un racconto breve su un vecchio orologiaio che ripara il tempo.",
]

ITALIAN_TECH = [
    "Spiega come funziona git rebase e quando conviene usarlo al posto di merge.",
    "Che differenza c'è tra un container Docker e una macchina virtuale?",
    "Spiega il modello TCP/IP strato per strato, con esempi.",
    "Quando conviene usare un database relazionale e quando uno documentale?",
    "Spiega cosa sono le SQL injection e come si prevengono.",
    "Spiega l'algoritmo di Dijkstra con un esempio passo per passo.",
    "Come funzionano i permessi dei file su Linux? Spiega chmod e chown.",
    "Spiega cos'è il machine learning supervisionato con un esempio concreto.",
    "Come si progetta una API REST ben fatta? Dammi le regole principali.",
    "Che cos'è l'integrazione continua e come si configura una pipeline di test?",
    "Spiega come funziona la memoria cache di una CPU e perché conta per le prestazioni.",
    "Spiega le espressioni regolari con dieci esempi utili.",
    "Che cosa fa un compilatore, dalla lettura del codice al file eseguibile?",
    "Spiega la differenza tra processi e thread in un sistema operativo.",
    "Come funziona HTTPS e cosa garantisce un certificato TLS?",
]

ENGLISH = [
    "Explain how vaccines train the immune system.",
    "Write a product announcement for a new open-source note-taking app.",
    "Summarize the main ideas of stoic philosophy.",
    "Write a polite email declining a meeting invitation and proposing another date.",
    "Explain the causes of the 2008 financial crisis in plain language.",
    "Describe the water cycle for a middle-school science class.",
    "Write a short science-fiction story about a lighthouse on Mars.",
    "Give a step-by-step guide to planting tomatoes in a small garden.",
    "Explain the difference between latency and bandwidth with everyday analogies.",
    "Write a cover letter for a data analyst position.",
    "Explain how a hash table works and what makes a good hash function.",
    "Compare Kubernetes and Docker Swarm in a table.",
    "Explain what a memory leak is and how to find one in a long-running service.",
    "Describe the architecture of a typical web application, from browser to database.",
    "Explain eventual consistency in distributed systems.",
]

CODE = [
    "Scrivi in Python uno script da riga di comando che rinomina in blocco i file di una cartella secondo uno schema "
    "con data.",
    "Write an async Python function that downloads a list of URLs concurrently with a limit of 5 at a time.",
    "Scrivi una classe Python per una coda con priorità, con test pytest.",
    "Write a React component in TypeScript for a searchable, paginated table.",
    "Scrivi in Rust una funzione che legge un file JSON di configurazione e valida i campi obbligatori.",
    "Write a Go HTTP server with two endpoints and graceful shutdown.",
    "Scrivi in C++ una classe matrice con somma, prodotto e trasposta, usando std::vector.",
    "Write a Java class that parses CSV lines with quoted fields.",
    "Scrivi uno script Bash che fa il backup di una cartella con rsync e ruota gli ultimi sette backup.",
    "Write SQL queries for monthly revenue per customer, top 10 products, and customers without orders.",
    "Scrivi una pagina HTML con CSS per un modulo di contatto accessibile e responsive.",
    "Write a docker-compose.yml for a web app with PostgreSQL, Redis and an nginx reverse proxy.",
    "Scrivi un workflow di GitHub Actions che esegue i test Python su tre versioni.",
    "Write a Dockerfile for a small Python web service, multi-stage, non-root user.",
    "Scrivi i test con Jest per una funzione che formatta importi in euro.",
    "Write a Kotlin data class and a function that groups orders by customer and sums totals.",
    "Write a Swift function that debounces calls to a closure.",
    "Scrivi in PHP una funzione che valida un indirizzo email e un numero di telefono italiano.",
    "Write a Lua function that deep-copies a table, handling cycles.",
    "Rifattorizza questo codice Python rendendolo leggibile e con type hints:\n"
    "def f(l):\n  r=[]\n  for i in range(len(l)):\n    if l[i]%2==0 and l[i]>10: r.append(l[i]*2)\n  return r",
    "Trova il bug e spiega la correzione:\n"
    "def media(valori):\n    totale = 0\n    for v in valori:\n        totale += v\n"
    "    return totale / len(valori) if valori else totale / 0",
    "Fai una revisione del codice in italiano: segnala problemi di sicurezza e di stile in questa funzione Flask:\n"
    "@app.route('/user')\ndef user():\n    q = request.args['id']\n"
    "    return db.execute(f'SELECT * FROM users WHERE id={q}').fetchall()",
    "Write a Python dataclass-based state machine for an order (created, paid, shipped, delivered, cancelled).",
    "Scrivi in TypeScript un client per una API REST con retry esponenziale e timeout.",
    "Write a regular expression and Python code that extracts dates in the formats 2026-10-29 and 29/10/2026.",
]

AGENT = [
    "Sei un agente di programmazione. Elenca i passi per aggiungere il login con email a una app Flask, poi scrivi "
    "il codice.",
    "Rispondi solo con un oggetto JSON che descrive una chiamata allo strumento 'read_file' con path 'src/main.py' e "
    "un motivo.",
    "Proponi la modifica come diff unificato: aggiungi un parametro timeout con default 30 alla funzione fetch(url) "
    "in client.py.",
    "Scrivi un messaggio di commit nel formato Conventional Commits per una correzione del parsing delle date, e un "
    "changelog.",
    "Crea una tabella markdown con i comandi git più usati, la descrizione e un esempio.",
    "Analizza questo log di errore e proponi la causa:\nTraceback (most recent call last):\n  File \"app.py\", "
    "line 42, in handler\n    user = users[request.json['id']]\nKeyError: 'id'",
    "Write the README of a small CLI tool that converts Markdown to PDF: installation, usage, options, license.",
    "Pianifica il refactoring di un modulo Python di 2000 righe in moduli più piccoli: proponi struttura e ordine dei "
    "passi.",
    "Spiega cosa fa questo comando e se è sicuro: find . -name '*.log' -mtime +7 -exec rm {} \\;",
    "Write unit tests for a function slugify(text) that lowercases, strips accents and replaces spaces with dashes.",
]

REASONING = [
    "Un negozio sconta un articolo del 20% e poi applica un ulteriore 10% sul prezzo scontato. Qual è lo sconto "
    "totale? Ragiona.",
    "Ho 3 scatole: una con due mele, una con due arance, una mista; tutte le etichette sono sbagliate. Come le "
    "correggo pescando un frutto solo?",
    "If a train leaves at 9:40 and travels 340 km at an average of 85 km/h, when does it arrive? Show your work.",
    "Quanti modi ci sono di sedere 5 persone a un tavolo rotondo? Spiega il ragionamento.",
    "Una vasca si riempie in 6 ore con un rubinetto e in 4 con un altro. Insieme quanto ci mettono? Ragiona passo "
    "per passo.",
]

PROMPTS = ITALIAN + ITALIAN_TECH + ENGLISH + CODE + AGENT + REASONING
