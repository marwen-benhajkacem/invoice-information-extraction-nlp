"""
Package `interface` : l'application Streamlit, découpée en petits modules.

    theme.py       identité visuelle (couleurs, polices, CSS)
    components.py  morceaux d'interface en HTML (reçu, fiches, étapes, encadrés)
    charts.py      graphiques Altair interactifs (couleurs fixes par méthode)
    data.py        chargement des données et résultats (avec cache), lancement d'une analyse
    pages/         une fonction par page

Aucun algorithme TALN n'est écrit ici : tout vient de `src/` (règle du projet).
"""
