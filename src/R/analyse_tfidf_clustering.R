# Analyse statistique du manuscrit d'escrime
# Projet TER - Université de Lille
# Auteur : Othmane Elfarouqy

library(dplyr)
library(tidytext)
library(tm)
library(tidyr)
library(FactoMineR)
library(factoextra)
library(readr)
library(ggplot2)

# Chargement des données
df_sections <- read_csv("../../data/Pi_ces_de_combat_et_descriptions.csv")

# Prétraitement du texte
# Définition des mots vides personnalisés
stopwords_custom <- c(
    stopwords("fr"), 
    "qu", "l", "t", "c", "d", "s", 
    "lorsqu", "quand", "ainsi", "peu", "plus", "bien"
)

# Tokenisation et calcul TF-IDF
df_words <- df_sections %>%
    unnest_tokens(word, Description) %>%
    filter(!word %in% stopwords_custom) %>%
    filter(nchar(word) > 2) %>%
    count(Titre, word, sort = TRUE) %>%
    bind_tf_idf(word, Titre, n)

# Filtrage par fréquence d'apparition
# On garde les mots apparaissant dans 3 à 90 documents
df_words <- df_words %>%
    group_by(word) %>%
    filter(n() > 2, n() < 90) %>%
    ungroup()

# Sélection des 300 mots les plus importants
top_terms <- df_words %>%
    group_by(word) %>%
    summarise(mean_tfidf = mean(tf_idf)) %>%
    top_n(300, mean_tfidf)

df_words <- df_words %>%
    semi_join(top_terms, by = "word")

# Construction de la matrice TF-IDF
matrice_tfidf <- df_words %>%
    select(Titre, word, tf_idf) %>%
    pivot_wider(names_from = word, values_from = tf_idf, values_fill = 0)

# Préparation pour l'ACP
rownames(matrice_tfidf) <- matrice_tfidf$Titre
matrice_tfidf <- matrice_tfidf[, -1]

# Suppression des colonnes à variance nulle
matrice_tfidf <- matrice_tfidf[, apply(matrice_tfidf, 2, var) != 0]

# Export de la matrice TF-IDF
write.csv(matrice_tfidf, "../../outputs/matrice_tfidf_finale.csv")

# Analyse en Composantes Principales
acp_result <- PCA(matrice_tfidf, graph = FALSE)

# Visualisation de l'ACP
png("../../outputs/pca_plot.png", width = 800, height = 600)
fviz_pca_ind(
    acp_result,
    label = "none",
    repel = TRUE,
    title = "Projection ACP des techniques d'escrime"
)
dev.off()

# Classification K-means
set.seed(123)
km <- kmeans(matrice_tfidf, centers = 4, nstart = 25)

# Visualisation des clusters
png("../../outputs/clusters_plot.png", width = 900, height = 700)
fviz_cluster(
    km,
    data = acp_result$ind$coord[, 1:5],
    geom = "point",
    ellipse.type = "convex",
    palette = "jco",
    ggtheme = theme_minimal(),
    main = "Classification des techniques (K-means, k=4)"
)
dev.off()

# Export des clusters
df_clusters <- data.frame(
    Titre = rownames(matrice_tfidf),
    Cluster = km$cluster
)

write.csv(
    df_clusters, 
    "../../outputs/clusters_pieces.csv", 
    row.names = FALSE
)

# Visualisation des 20 mots les plus significatifs
top_words <- df_words %>%
    arrange(desc(tf_idf)) %>%
    slice(1:20)

png("../../outputs/top20_tfidf.png", width = 900, height = 700)
ggplot(top_words, aes(x = reorder(word, tf_idf), y = tf_idf, fill = Titre)) +
    geom_col(show.legend = FALSE) +
    coord_flip() +
    labs(
        title = "Top 20 des termes techniques les plus discriminants",
        x = "Terme",
        y = "Score TF-IDF"
    ) +
    theme_minimal()
dev.off()

cat("Analyse terminee\n")
cat("Fichiers generes dans outputs/\n")
