# Laboratoire de recherche ML

Projet autonome d'assistance à la recherche en apprentissage automatique :
planification, génération de code, audit statique anti-fuite, exécution locale
avec confirmation humaine et rédaction basée sur des résultats structurés.

Ce projet s'inspire d'Agent Laboratory de Schmidgall et al. (2025). Toute
réutilisation de code de ce projet doit respecter sa licence MIT et conserver
les avis de copyright et de licence applicables.

## Prérequis et installation

Python 3.10 ou plus récent est recommandé.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install pyyaml openai anthropic
```
