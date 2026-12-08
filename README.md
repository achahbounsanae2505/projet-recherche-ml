# Laboratoire de recherche ML — Version 2

Pipeline de recherche ML reproductible : planification, bibliographie issue des
API publiques arXiv/Semantic Scholar, génération et audit du protocole,
expériences multi-graines, figures, analyse XAI, relecture critique et rédaction.
Le mode mock est entièrement local et synthétique; il ne constitue jamais une
preuve scientifique.

## Installation

Python 3.10+ recommandé. Les dépendances du protocole expérimental et les SDK
des fournisseurs LLM sont déclarés dans `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Le routeur prend en charge Claude (Anthropic), OpenAI, DeepSeek, Ollama
(compatible API OpenAI, par défaut `http://localhost:11434/v1`) et `mock`.
Les clés API sont lues depuis l'environnement (`ANTHROPIC_API_KEY`,
`OPENAI_API_KEY`, `DEEPSEEK_API_KEY`). Ollama local n'exige pas de clé.
Le budget facture les fournisseurs configurés et le mode local/mock coûte zéro.

## Exécution

Le fichier `config.yaml` utilise `mock` par défaut, sans clé ni réseau :

```bash
python main.py --question "Comparer des méthodes de classification" --no-copilot
```

Pour une étude réelle, fournissez un CSV et sa cible :

```bash
python main.py --question "Question scientifique" \
  --data data/etude.csv --target outcome
```

Sans chemin de données, l'agent de code reçoit l'identifiant OpenML configuré
(`dataset.openml_data_id`, par défaut 15) et la colonne cible. Le téléchargement
OpenML requiert un accès réseau. En mode interactif, le copilote demande les
validations humaines aux étapes du plan, du code, des résultats et du rapport.
`--no-copilot` désactive ces confirmations pour les exécutions automatisées.

## Protocole et artefacts

- `protocol.random_seeds` impose entre 3 et 5 graines; le défaut est 5.
- Le code expérimental doit rapporter les résultats par graine, moyenne et
  écart-type, et une comparaison appariée (test t ou Wilcoxon) avec p-value.
- Les figures ROC/PR et matrice de confusion sont obligatoires; l'importance des
  variables/SHAP est ajoutée quand elle est disponible. Les PNG doivent être
  validés à 300 DPI avant la rédaction.
- arXiv et Semantic Scholar ne sont interrogés qu'en ligne. Les notices
  authentifiées, leurs clés BibTeX et une synthèse descriptive sont enregistrées
  dans `references.bib`, `etat_de_lart.md` et `bibliography.json`. Les erreurs
  réseau sont conservées et ne produisent jamais de références de remplacement.
- Les artefacts de chaque exécution sont placés dans `results/run_.../` :
  `raw_results.json`, `execution_summary.json`, `references.bib`,
  `etat_de_lart.md`, `review.json`, le rapport et `figures/`.
- Le rédacteur contrôle les nombres avec `Decimal` contre les résultats
  structurés; les citations de rapport sont validées contre les clés BibTeX
  récupérées.

Le protocole généré doit être examiné avant toute publication. L'audit statique
AST est heuristique et le sous-processus de l'expérience n'est pas un sandbox.
Vérifiez le code généré et les sources de données avant de l'exécuter.

## Routage multi-LLM

Les phases sont configurées dans `config.yaml`. Le profil par défaut utilise
uniquement `mock`. Le bloc `phases_multi_llm_example` montre une répartition
Claude / OpenAI / DeepSeek; copiez ses valeurs dans `phases` pour l'activer,
renseignez les variables d'environnement nécessaires et configurez les tarifs
actuels `input_usd_per_million` et `output_usd_per_million`. Pour Ollama,
remplacez un alias de phase par `ollama_local` et vérifiez que le serveur local
est lancé.

## Tests

```bash
python -m unittest discover -s tests -v
python main.py --question "Vérification locale du pipeline" --no-copilot
```

Ce dernier exemple produit exclusivement une démonstration synthétique sans
requête réseau ni affirmation scientifique.

## Attribution

Ce projet s'inspire d'Agent Laboratory de Schmidgall et al. (2025). Toute
réutilisation de code de ce projet doit respecter sa licence MIT et conserver
les avis de copyright et de licence applicables.
