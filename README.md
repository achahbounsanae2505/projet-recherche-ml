# Laboratoire de recherche ML

Un assistant qui transforme une question de recherche en un plan
d'expérimentation ML, puis aide à produire du code, des résultats, des figures
et un rapport. Il peut aussi chercher des références dans arXiv et Semantic
Scholar.

**Important :** le mode démo (`mock`) sert à vérifier que le logiciel
fonctionne. Il fabrique des données synthétiques et ne répond pas réellement à
votre question scientifique. Pour travailler sur votre sujet, utilisez un
modèle LLM (par exemple DeepSeek ou Ollama) et des données réelles.

## Démarrage rapide

### 1. Installer le projet

Installez Python 3.10 ou plus récent, puis ouvrez un terminal.

```bash
git clone https://github.com/achahbounsanae2505/projet-recherche-ml.git
cd projet-recherche-ml
python -m venv .venv
```

Activez l'environnement Python :

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Installez les dépendances :

```bash
python -m pip install -r requirements.txt
```

### 2. Essayer la démo sans compte ni clé

```bash
python main.py --question "Comparer des méthodes de classification" --no-copilot
```

Cette commande fonctionne hors ligne avec `mock`. Elle montre le parcours
complet et crée des artefacts, mais les résultats sont synthétiques : ne les
utilisez pas comme résultats de recherche.

### 3. Faire un essai sur votre question

Pour une vraie expérimentation, configurez un fournisseur LLM dans la section
`phases` de `config.yaml`. Le plus simple pour commencer avec un service en
ligne est DeepSeek.

1. Créez une clé API depuis votre compte DeepSeek.
2. Définissez-la dans le terminal, sans la coller dans le dépôt :

   ```bash
   # macOS / Linux
   export DEEPSEEK_API_KEY="votre-cle"

   # Windows PowerShell
   $env:DEEPSEEK_API_KEY = "votre-cle"
   ```

3. Dans `config.yaml`, remplacez le bloc `phases` par :

   ```yaml
   phases:
     planification: "deepseek_chat"
     bibliographie: "mock"
     audit: "mock"
     generation_code: "deepseek_chat"
     interpretation_resultats: "mock"
     analyse_xai: "mock"
     redaction_rapport: "deepseek_chat"
     review: "deepseek_chat"
   ```

4. Dans `models.deepseek_chat`, renseignez les tarifs actuels du fournisseur
   pour `input_usd_per_million` et `output_usd_per_million`. Ils sont `null`
   par défaut : le routeur refuse de lancer un appel payant sans ces valeurs.
5. Lancez le programme en mode interactif :

   ```bash
   python main.py
   ```

   Répondez à la question de recherche et, si vous le souhaitez, indiquez le
   chemin d'un CSV et le nom de sa colonne cible. Le copilote demande ensuite
   confirmation aux étapes importantes.

Ne partagez jamais votre clé API dans une conversation, un fichier suivi par
Git ou une capture d'écran. Le fichier `.env.example` est un exemple seulement :
le programme ne charge pas automatiquement les fichiers `.env`.

### Autres modèles

- **Ollama local :** pas de clé API, mais Ollama doit être installé, démarré et
  avoir un modèle téléchargé. Remplacez `deepseek_chat` par `ollama_local` dans
  les phases qui doivent utiliser le modèle local.
- **OpenAI ou Claude :** même principe; renseignez la variable d'environnement
  indiquée dans `config.yaml`, puis configurez les tarifs actuels du modèle.
- Les noms de fournisseurs et modèles disponibles se trouvent dans
  `config.yaml`. Le budget maximal par exécution est configurable dans
  `budget.max_usd`.

## Données et question de recherche

Vous pouvez fournir vos propres données tabulaires :

```bash
python main.py \
  --question "La méthode A améliore-t-elle la détection de la classe positive ?" \
  --data data/etude.csv \
  --target outcome
```

Le fichier CSV doit exister et contenir la colonne cible indiquée après
`--target`. Placez vos données dans un emplacement local approprié; le dossier
`data/` est ignoré par Git.

Si aucun fichier n'est fourni, le codeur reçoit l'identifiant OpenML configuré
dans `dataset.openml_data_id` (par défaut `15`) comme source possible. Le
téléchargement nécessite Internet et le code généré doit être vérifié avant
l'exécution. Pour votre premier essai, un CSV connu et une cible bien définie
sont préférables.

La recherche bibliographique utilise les API publiques d'arXiv et de Semantic
Scholar; aucune clé API n'est demandée pour ces recherches, mais une connexion
Internet est nécessaire. Si les services sont indisponibles, le rapport le
signale et aucune référence n'est inventée.

## Ce que produit une exécution

Chaque exécution crée un nouveau dossier `results/run_.../` avec notamment :

- `plan.json` : question, hypothèses et protocole proposé;
- `experiment.py` : code expérimental généré;
- `raw_results.json` : résultats structurés;
- `figures/` : figures ROC/PR, matrice de confusion et importance des variables
  si elle est disponible;
- `references.bib`, `bibliography.json` et `etat_de_lart.md` : références
  retrouvées et synthèse bibliographique;
- `review.json` : retour de relecture;
- `rapport_final.md` (ou `.tex`) : rapport final;
- `budget.json` : estimation des coûts d'API.

Le protocole demande de 3 à 5 graines aléatoires, des moyennes et écarts-types,
un test statistique apparié avec p-value et des figures PNG à 300 DPI. Le
programme vérifie certains de ces éléments dans les résultats avant la
rédaction. Le rapport contrôle aussi les nombres avec `Decimal` et les
citations contre les références retrouvées.

## Copilote et précautions

Par défaut, le mode interactif vous permet d'examiner et d'approuver le plan,
le code, les résultats et le rapport. Gardez-le activé tant que vous
n'inspectez pas le code généré.

L'option `--no-copilot` supprime les confirmations pour l'automatisation :

```bash
python main.py --question "Ma question" --no-copilot
```

Ne l'utilisez pas à l'aveugle. L'audit du code est une vérification statique
heuristique, **pas** une preuve d'absence d'erreur ou de fuite de données. Le
script expérimental s'exécute avec les permissions de votre compte; ce
processus n'est pas isolé dans un sandbox. Vérifiez le code, la provenance des
données et les résultats avant toute publication.

Les résultats générés ne garantissent pas une conclusion correcte ni une
acceptation par une revue. Une comparaison avec Agent Laboratory exige le même
sujet, les mêmes données, le même modèle et un budget comparable; une exécution
unique ne suffit pas pour conclure qu'un système est meilleur.

## Lancer les tests du projet

```bash
python -m unittest discover -s tests -v
```

## Attribution

Ce projet s'inspire d'Agent Laboratory de Schmidgall et al. (2025). Toute
réutilisation de code de ce projet doit respecter sa licence MIT et conserver
les avis de copyright et de licence applicables.
