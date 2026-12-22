# ============================================================
# 👗 FASHION MNIST CLASSIFICATION
# Application Streamlit avec TensorFlow et CNN
# ============================================================

import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import io

from PIL import Image
from sklearn.metrics import confusion_matrix, classification_report


# ============================================================
# 1. CONFIGURATION DE LA PAGE
# ============================================================

st.set_page_config(
    page_title="Fashion MNIST Classification",
    page_icon="👗",
    layout="wide"
)

st.title("👗 Fashion MNIST Classification")

st.markdown("""
Cette application utilise un réseau de neurones convolutif (CNN)
pour reconnaître automatiquement différents types de vêtements
à partir d'images.
""")


# ============================================================
# 2. NOMS DES CLASSES
# ============================================================

CLASS_NAMES = [
    "T-shirt / Top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]


# ============================================================
# 3. CHARGEMENT DU DATASET ET ENTRAÎNEMENT DU MODÈLE
# ============================================================

@st.cache_resource
def train_model():

    # Charger le dataset Fashion MNIST
    (x_train, y_train), (x_test, y_test) = (
        tf.keras.datasets.fashion_mnist.load_data()
    )

    # Normaliser les pixels entre 0 et 1
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # Ajouter le canal de couleur pour le CNN
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)

    # Construire le réseau de neurones convolutif
    model = tf.keras.Sequential([

        tf.keras.Input(shape=(28, 28, 1)),

        # Couche de convolution
        tf.keras.layers.Conv2D(
            filters=128,
            kernel_size=(3, 3),
            activation="relu"
        ),

        # Réduction des dimensions
        tf.keras.layers.MaxPooling2D(
            pool_size=(2, 2)
        ),

        # Transformer les cartes de caractéristiques en vecteur
        tf.keras.layers.Flatten(),

        # Couche de classification
        tf.keras.layers.Dense(
            units=10,
            activation="softmax"
        )
    ])

    # Compiler le modèle
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["sparse_categorical_accuracy"]
    )

    # Arrêt anticipé si le modèle ne progresse plus
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )

    # Entraîner le modèle
    history = model.fit(
        x_train,
        y_train,
        epochs=10,
        batch_size=128,
        validation_split=0.2,
        callbacks=[early_stopping],
        verbose=0
    )

    # Évaluer le modèle
    test_loss, test_accuracy = model.evaluate(
        x_test,
        y_test,
        verbose=0
    )

    # Faire les prédictions
    probabilities = model.predict(
        x_test,
        verbose=0
    )

    y_pred = np.argmax(probabilities, axis=1)

    # Matrice de confusion
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=list(range(10))
    )

    # Rapport de classification
    report = classification_report(
        y_test,
        y_pred,
        target_names=CLASS_NAMES,
        zero_division=0
    )

    return (
        model,
        x_train,
        y_train,
        x_test,
        y_test,
        history,
        test_loss,
        test_accuracy,
        y_pred,
        cm,
        report
    )


# ============================================================
# 4. CHARGEMENT ET ENTRAÎNEMENT
# ============================================================

with st.spinner(
    "Chargement de Fashion MNIST et entraînement du modèle CNN..."
):

    try:

        (
            model,
            x_train,
            y_train,
            x_test,
            y_test,
            history,
            test_loss,
            test_accuracy,
            y_pred,
            cm,
            report
        ) = train_model()

    except Exception as e:

        st.error(f"Erreur lors du chargement ou de l'entraînement : {e}")
        st.stop()


# ============================================================
# 5. MENU DE NAVIGATION
# ============================================================

st.sidebar.header("📌 Navigation")

menu = st.sidebar.radio(
    "Choisir une page",
    [
        "Accueil",
        "Exploration des données",
        "Visualisations",
        "Performance du modèle",
        "Tester une image",
        "Téléchargement"
    ],
    key="main_navigation"
)


# ============================================================
# 6. PAGE ACCUEIL
# ============================================================

if menu == "Accueil":

    st.header("🏠 Tableau de bord")

    # Indicateurs principaux
    col1, col2, col3 = st.columns(3)

    col1.metric("Images d'entraînement", f"{len(x_train):,}")
    col2.metric("Images de test", f"{len(x_test):,}")
    col3.metric("Nombre de catégories", 10)

    st.markdown("---")

    st.subheader("Présentation du projet")

    st.write("""
    Fashion MNIST est un dataset contenant des images de vêtements
    et d'accessoires en niveaux de gris.

    Le dataset comprend 10 catégories :

    - T-shirt / Top
    - Pantalon
    - Pull
    - Robe
    - Manteau
    - Sandale
    - Chemise
    - Basket
    - Sac
    - Bottine

    Le modèle CNN apprend à reconnaître les caractéristiques
    visuelles de chaque catégorie.
    """)

    st.subheader("Exemples d'images")

    # Afficher les dix premières images
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))

    for i, ax in enumerate(axes.flat):

        ax.imshow(x_train[i].reshape(28, 28), cmap="gray")
        ax.set_title(CLASS_NAMES[int(y_train[i])])
        ax.axis("off")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# ============================================================
# 7. EXPLORATION DES DONNÉES
# ============================================================

elif menu == "Exploration des données":

    st.header("🔎 Exploration du dataset")

    col1, col2 = st.columns(2)

    col1.metric("Images d'entraînement", len(x_train))
    col2.metric("Images de test", len(x_test))

    st.markdown("---")

    st.subheader("Dimensions des images")

    st.write("Taille des images : 28 × 28 pixels")
    st.write("Canaux : 1 (niveaux de gris)")

    st.subheader("Statistiques des pixels")

    stats = pd.DataFrame({
        "Statistique": ["Minimum", "Maximum", "Moyenne"],
        "Valeur": [
            float(np.min(x_train)),
            float(np.max(x_train)),
            float(np.mean(x_train))
        ]
    })

    st.dataframe(stats, use_container_width=True)

    st.subheader("Répartition des classes")

    class_distribution = pd.DataFrame({
        "Classe": CLASS_NAMES,
        "Nombre d'images": [
            int(np.sum(y_train == i)) for i in range(10)
        ]
    })

    st.dataframe(
        class_distribution,
        use_container_width=True
    )


# ============================================================
# 8. VISUALISATIONS
# ============================================================

elif menu == "Visualisations":

    st.header("📊 Visualisations")

    # Distribution des classes
    st.subheader("Distribution des catégories")

    fig, ax = plt.subplots(figsize=(11, 5))

    counts = [
        np.sum(y_train == i) for i in range(10)
    ]

    ax.bar(CLASS_NAMES, counts)

    ax.set_xlabel("Catégories")
    ax.set_ylabel("Nombre d'images")
    ax.tick_params(axis="x", rotation=45)

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    # Afficher des exemples
    st.subheader("Exemples d'images par catégorie")

    fig, axes = plt.subplots(2, 5, figsize=(12, 5))

    for i, ax in enumerate(axes.flat):

        # Trouver une image de chaque classe
        index = np.where(y_train == i)[0][0]

        ax.imshow(x_train[index].reshape(28, 28), cmap="gray")
        ax.set_title(CLASS_NAMES[i])
        ax.axis("off")

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    # Distribution des pixels
    st.subheader("Distribution des valeurs des pixels")

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.hist(
        x_train[0].flatten(),
        bins=30
    )

    ax.set_xlabel("Valeur du pixel")
    ax.set_ylabel("Fréquence")

    st.pyplot(fig)
    plt.close(fig)


# ============================================================
# 9. PERFORMANCE DU MODÈLE
# ============================================================

elif menu == "Performance du modèle":

    st.header("🤖 Évaluation du modèle CNN")

    # Métriques
    col1, col2 = st.columns(2)

    col1.metric(
        "Test Accuracy",
        f"{test_accuracy * 100:.2f}%"
    )

    col2.metric(
        "Test Loss",
        f"{test_loss:.4f}"
    )

    st.markdown("---")

    # Courbes d'apprentissage
    st.subheader("Évolution de l'entraînement")

    history_df = pd.DataFrame(history.history)
    history_df["Epoch"] = range(1, len(history_df) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    # Courbe de la loss
    axes[0].plot(
        history_df["Epoch"],
        history_df["loss"],
        label="Training Loss"
    )

    axes[0].plot(
        history_df["Epoch"],
        history_df["val_loss"],
        label="Validation Loss"
    )

    axes[0].set_title("Model Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    # Courbe de l'accuracy
    axes[1].plot(
        history_df["Epoch"],
        history_df["sparse_categorical_accuracy"],
        label="Training Accuracy"
    )

    axes[1].plot(
        history_df["Epoch"],
        history_df["val_sparse_categorical_accuracy"],
        label="Validation Accuracy"
    )

    axes[1].set_title("Model Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    # Matrice de confusion
    st.subheader("Matrice de confusion")

    fig, ax = plt.subplots(figsize=(10, 8))

    ax.imshow(cm, cmap="Blues")

    ax.set_xticks(range(10))
    ax.set_yticks(range(10))

    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticklabels(CLASS_NAMES)

    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")

    # Ajouter les valeurs dans les cellules
    for i in range(10):
        for j in range(10):

            ax.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center"
            )

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    # Rapport de classification
    st.subheader("Rapport de classification")

    st.code(report)


# ============================================================
# 10. TESTER UNE IMAGE
# ============================================================

elif menu == "Tester une image":

    st.header("🖼️ Tester une image")

    st.write("""
    Importez une image de vêtement pour que le modèle
    tente d'identifier sa catégorie.

    Pour de meilleurs résultats, utilisez une image contenant
    un seul vêtement, bien visible sur un fond simple.
    """)

    uploaded_image = st.file_uploader(
        "Importer une image",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_image is not None:

        try:

            # Ouvrir l'image et la convertir en niveaux de gris
            image = Image.open(uploaded_image).convert("L")

            # Redimensionner en 28 x 28 pixels
            image = image.resize((28, 28))

            # Convertir en tableau NumPy
            image_array = np.array(image).astype("float32")

            # Normaliser entre 0 et 1
            image_array = image_array / 255.0

            # Ajouter les dimensions attendues par le CNN
            image_array = image_array.reshape(1, 28, 28, 1)

            col1, col2 = st.columns(2)

            with col1:

                st.subheader("Image importée")

                st.image(
                    image,
                    width=200,
                    caption="Image redimensionnée en 28 × 28"
                )

            with col2:

                st.subheader("Résultat")

                # Prédiction
                probabilities = model.predict(
                    image_array,
                    verbose=0
                )[0]

                predicted_class = int(np.argmax(probabilities))

                confidence = float(probabilities[predicted_class])

                st.success(
                    f"Catégorie prédite : {CLASS_NAMES[predicted_class]}"
                )

                st.metric(
                    "Confiance du modèle",
                    f"{confidence * 100:.2f}%"
                )

                st.progress(confidence)

            # Probabilités de toutes les catégories
            st.subheader("Probabilités par catégorie")

            probability_df = pd.DataFrame({
                "Catégorie": CLASS_NAMES,
                "Probabilité (%)": probabilities * 100
            }).sort_values(
                "Probabilité (%)",
                ascending=False
            )

            st.dataframe(
                probability_df,
                use_container_width=True
            )

            st.bar_chart(
                probability_df.set_index("Catégorie")
            )

            st.warning(
                "Attention : une image personnelle redimensionnée "
                "n'a pas nécessairement le même aspect que les images "
                "Fashion MNIST. La prédiction peut donc être moins fiable."
            )

        except Exception as e:

            st.error(f"Impossible de traiter cette image : {e}")


# ============================================================
# 11. TÉLÉCHARGEMENT
# ============================================================

elif menu == "Téléchargement":

    st.header("📥 Télécharger les fichiers")

    st.subheader("Télécharger le modèle CNN")

    if st.button("Préparer le modèle à télécharger"):

        # Sauvegarder temporairement le modèle
        import tempfile
        import os

        with tempfile.TemporaryDirectory() as temp_dir:

            model_path = os.path.join(
                temp_dir,
                "fashion_mnist_cnn.keras"
            )

            model.save(model_path)

            with open(model_path, "rb") as file:
                model_bytes = file.read()

        st.download_button(
            label="Télécharger le modèle",
            data=model_bytes,
            file_name="fashion_mnist_cnn.keras",
            mime="application/octet-stream"
        )

    st.markdown("---")

    st.subheader("Télécharger les prédictions")

    prediction_df = pd.DataFrame({
        "Classe réelle": [
            CLASS_NAMES[int(i)] for i in y_test
        ],
        "Classe prédite": [
            CLASS_NAMES[int(i)] for i in y_pred
        ]
    })

    csv_data = prediction_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Télécharger les prédictions CSV",
        data=csv_data,
        file_name="fashion_mnist_predictions.csv",
        mime="text/csv"
    )