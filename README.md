# 👗 Fashion MNIST Classification

Application Streamlit qui reconnaît des vêtements (dataset Fashion MNIST)
avec un réseau de neurones convolutif (CNN) TensorFlow.

## Lancer l'application en local

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Application en ligne : https://fashion-mnist-cnn-app.streamlit.app

## Déployer sur Streamlit Community Cloud

1. Pousser `streamlit_app.py`, `requirements.txt` et les autres fichiers du
   projet dans le dépôt GitHub.
2. Dans Streamlit Community Cloud, choisir le dépôt et le fichier
   `streamlit_app.py`.
3. Déployer l'application, puis cliquer sur « Reboot » si nécessaire.

L'entraînement du CNN prend plusieurs minutes à la première ouverture.
Ensuite, le modèle est gardé en cache tant que l'application tourne.
