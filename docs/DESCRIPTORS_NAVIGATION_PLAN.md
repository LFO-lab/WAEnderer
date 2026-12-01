# Plan d’implémentation de la navigation par descripteurs

Ajouter **Descriptors** à l’onglet **Perform** de WÆnderer. L’utilisateur active de un à cinq descripteurs et règle une cible entre `0` et `1` pour chacun. Le moteur cherche une trame réelle du corpus selon ces seules dimensions et décode un segment à partir de cette trame. La carte PCA ou UMAP indique la position associée à l’audio en cours. Chaque curseur affiche la cible réglée et un repère distinct pour la valeur associée à la lecture.

La première version cible le pipeline Web `waenderer-serve` et réutilise ses décodeurs ONNX et PyTorch. Comme pour les autres modes de Perform, on choisit le mode à l’arrêt. Les axes et leurs cibles se règlent ensuite pendant la lecture. Un geste immobile maintient la sélection dans la même région.

## 1. Enregistrer les valeurs destinées aux curseurs

- Définir un catalogue de cinq axes à partir des mesures existantes. Utiliser le centroïde spectral pour la brillance, le log-RMS pour le niveau, l’étalement spectral, la platitude spectrale et la fréquence de rolloff. Activer par défaut les deux premiers axes disponibles dans cet ordre.
- Enregistrer les cinq colonnes et leurs identifiants dans des champs optionnels de `corpus.npz`. Les prélever dans `descriptor_concat` après le retrait des silences, sur les mêmes lignes que `Z_concat`, avant la standardisation, l’écrêtage et la pondération de Manual. Utiliser la sortie du prétraitement existant pour alimenter ces champs.
- Au chargement dans `serve.py`, valider les dimensions, les identifiants et l’alignement des lignes. Normaliser chaque colonne à partir de son minimum et de son maximum parmi les trames retenues. Écarter du catalogue les colonnes constantes ou contenant des valeurs non finies. Si le catalogue est vide, annoncer l’indisponibilité du mode et sa raison.
- Pour les corpus antérieurs, lire les colonnes nommées correspondantes dans `manual_desc_weighted`. Ces cinq axes ont des poids fixes positifs et échappent à la modulation appliquée au pitch et au chroma. Normaliser la plage archivée et afficher **Échelle approximative** dans Perform, car l’écrêtage d’origine a pu fusionner des extrêmes. Un nouveau prétraitement fournit l’échelle min–max complète. Prévoir un état d’indisponibilité distinct si les champs présents sont incohérents.

**Validation.** Vérifier qu’une trame garde la même identité entre mesures, latents et carte après le retrait des silences. Couvrir les nouveaux corpus, les anciens corpus nommés, les données absentes ou incohérentes, les colonnes constantes et les valeurs non finies. [Extraction et préparation des descripteurs](../stable_audio_wanderer/cli/preprocess.py#L364) · [Chargement Perform](../stable_audio_wanderer/cli/serve.py#L39)

## 2. Construire la recherche par descripteurs

- Isoler la sélection dans un composant testable. À partir de la matrice normalisée immuable et des cibles par identifiant, il renvoie l’indice de trame et l’écart à la cible. Calculer la distance `sqrt(mean((valeur − cible)²))` sur les axes actifs, avec des poids égaux. Départager les égalités par l’indice de trame.
- Commencer par une recherche exhaustive vectorisée. Préparer les colonnes actives lors d’un changement d’axes et réutiliser le résultat tant que la configuration et les cibles n’ont pas changé. Une recherche s’exécute dans le coordinateur de décodage, à partir du dernier instantané complet des commandes. Le glissement d’un curseur remplace la cible en attente.
- Garder l’ancre précédente lorsque sa distance reste à une petite marge de la meilleure distance. Réinitialiser cette préférence lors d’un changement d’axes ou d’un nouveau Start. Pour une cible en dehors des combinaisons présentes dans le corpus, sélectionner le meilleur compromis selon la même distance.
- Initialiser les cibles à la médiane de chaque axe. Lors d’un ajout d’axe pendant la lecture, partir de la valeur de la trame jouée si elle est disponible. Conserver les cibles des axes déjà actifs.

**Validation.** Couvrir les sélections de un à cinq axes, les égalités, une cible impossible, les changements d’axes et la stabilité sous de petits gestes. Mesurer le coût de la recherche sur BurntMemory et sur un corpus local plus grand, avec cinq axes actifs. Comparer le coût au budget du plus petit hop pour décider si un index apporterait un gain utile.

## 3. Intégrer le mode au transport audio

- Instancier le moteur dans `serve.py` en chargeant le corpus et le passer au `DecoderTransportController`. Ajouter des branches explicites pour la disponibilité, Start et la fabrication des requêtes. Le moteur Descriptors fournit directement une ancre au transport. Les transitions entre tailles de fenêtre passent par les générations et le prébuffer existants.
- Définir le rendu initial comme une fenêtre source commençant à l’ancre. Lire `T` trames dans le même fichier et répéter la dernière trame si la fenêtre dépasse la fin. Réutiliser l’assemblage latent et l’overlap-add actuels. Cette convention place l’ancre dans le premier hop signalé au lecteur, y compris aux dernières trames du fichier. Le planificateur actuel de Manual peut reculer la fenêtre à cet endroit, et le lecteur attribue le hop aux premiers indices de la requête.
- Utiliser la même ancre pour les fenêtres fixes et adaptatives. Alimenter la logique adaptative avec le déplacement de l’ancre et le mouvement des cibles comparables, puis réinitialiser la mesure de mouvement lorsque la liste des axes change. Garder la recherche hors du callback audio. Les changements de cibles alimentent les prochaines requêtes de décodage et la file continue de jouer dans l’ordre.

**Validation.** Avec le décodeur de test, vérifier Start/Stop, les changements de `T` et les entrées rapides. Vérifier que le premier hop représente l’ancre, y compris pour une ancre en fin de fichier et un fichier plus court que `T`. Contrôler l’alignement entre les indices de provenance et les hops PCM, puis vérifier qu’un changement de corpus réinitialise l’ancre et les cibles. [Transport](../stable_audio_wanderer/runtime/decoder_transport.py#L414) · [Provenance des hops](../stable_audio_wanderer/runtime/decoder_transport.py#L664)

## 4. Relier le transport à l’interface Web

- Publier la disponibilité, le catalogue, la qualité de l’échelle et un identifiant de liaison au corpus. Faire porter à une commande WebSocket la configuration complète des axes actifs et de leurs cibles. Valider atomiquement de un à cinq identifiants uniques et des valeurs finies dans `[0, 1]`. Rejeter les commandes d’une liaison remplacée et renvoyer l’état accepté. À la reconnexion, réhydrater le panneau à partir de l’état serveur de la liaison courante.
- Ajouter l’onglet **Descriptors**, un sélecteur d’axe par curseur et les commandes d’ajout et de retrait. Limiter l’envoi à la dernière configuration pendant un glissement et envoyer sa valeur finale au relâchement. Désactiver l’onglet si le mode est indisponible, avec la raison donnée par le serveur.
- Publier les valeurs de lecture à partir de l’indice présenté par le lecteur au rythme audio, en utilisant la même ligne que pour le curseur de la carte. Il s’agit des descripteurs analysés dans le corpus à cet endroit. Afficher le second repère dès que le rendu de ce mode a commencé et l’effacer quand l’audio s’arrête, que la connexion tombe ou que le corpus change. Au prébuffer, garder l’affichage de la cible.
- Conserver la carte partagée et ses contrôles de caméra. En mode Descriptors, les curseurs pilotent la sélection. Adapter le gestionnaire de clic de la carte, qui envoie actuellement un `cursor_index` aux modes autres que Manual.

**Validation.** Ajouter des cas WebSocket pour la validation atomique, la reconnexion et le remplacement de corpus. Vérifier dans le navigateur l’ajout et le retrait d’axes, le glissement et le réglage au clavier, le décalage visible entre cible et lecture, l’état de prébuffer et la remise à zéro de l’affichage au chargement d’un autre corpus. [État de présentation WebSocket](../stable_audio_wanderer/runtime/ws_server.py#L357) · [Interface Perform](../web/sketch.js#L1432)

## 5. Valider sur un corpus réel et documenter

- Faire un essai avec BurntMemory pour la compatibilité et avec un petit corpus prétraité sur la branche pour l’échelle exacte. Essayer un balayage de brillance, un balayage sur deux axes, une combinaison peu représentée et des gestes rapides sur cinq axes. Écouter les changements de fichiers et les sélections près des fins de fichier, où le maintien de la dernière trame peut s’entendre.
- Vérifier une session avec chacun des deux moteurs Web disponibles, une fenêtre fixe et une fenêtre adaptative. Comparer la latence entre le geste et le son, les sous-alimentations du buffer et la dérive entre la carte et la lecture. Rejouer les tests de Manual, Wander et Reorganized qui partagent le transport, le WebSocket et la carte.
- Documenter dans le README comment interpréter `0–1`, le repère de lecture et l’indication **Échelle approximative**. Le mode est prêt lorsque la cible, le son et le point sur la carte restent compréhensibles pendant un geste lent, un saut et un changement de corpus.
