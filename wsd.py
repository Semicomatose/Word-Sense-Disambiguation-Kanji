import numpy as np
import fugashi
from collections import Counter
from scipy.sparse import lil_matrix
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

CORPUS_PATH = "jpn_sentences.tsv"
MIN_FREQUENCY = 5
STOPWORD_TAGS = {"助詞", "助動詞", "補助記号", "記号"}
WINDOW_SIZE = 3
MAX_RANK = 100

tagger = fugashi.Tagger()

def tokenize(corpus_path, target):
    tokenized_sentences = []
    word_counts = Counter()

    with open(corpus_path, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            text = parts[2]

            temp_tokens = []
            for token in tagger(text):
                surface = token.surface
                pos1 = token.feature.pos1
                pron = token.feature.lForm
                lemma = token.feature.lemma or surface

                if pos1 in STOPWORD_TAGS or not surface.strip():
                    continue

                if target in surface and pron:
                    token_string = f"{lemma}_{pron}"
                else:
                    token_string = lemma

                temp_tokens.append(token_string)
                word_counts[token_string] += 1

            if len(temp_tokens) >= 2:
                tokenized_sentences.append(temp_tokens)

    return tokenized_sentences, word_counts

def build_cooccurence(sentences, word_indices, window_size):
    n = len(word_indices)
    cooccurence_matrix = lil_matrix((n, n), dtype=np.float64)

    for s in sentences:
        indices = [word_indices[word] for word in s if word in word_indices]

        for i, target_id in enumerate(indices):
            start = max(0, i - window_size)
            end = min(len(indices), i + window_size + 1)

            for j in range(start, end):
                if i != j:
                    cooccurence_matrix[target_id, indices[j]] += 1

    return cooccurence_matrix.tocsr()

def apply_ppmi(cooccurence_matrix):
    copy = cooccurence_matrix.tocoo()

    total_cooccurence = cooccurence_matrix.sum()
    row_sum = np.array(cooccurence_matrix.sum(axis=1)).flatten()
    col_sum = np.array(cooccurence_matrix.sum(axis=0)).flatten()

    p_ij = copy.data / total_cooccurence
    p_i = row_sum[copy.row] / total_cooccurence
    p_j = col_sum[copy.col] / total_cooccurence

    pmi = np.log2(p_ij / (p_i * p_j + 1e-12))
    ppmi = np.maximum(0, pmi)

    ppmi_matrix = csr_matrix((ppmi, (copy.row, copy.col)), shape=cooccurence_matrix.shape, dtype=np.float64)
    ppmi_matrix.eliminate_zeros()

    return ppmi_matrix

def apply_truncated_svd(ppmi_matrix, component_count):
    feature_count = ppmi_matrix.shape[1]
    safe_count = min(component_count, feature_count - 1)

    svd = TruncatedSVD(safe_count)
    embeddings = svd.fit_transform(ppmi_matrix)

    return embeddings

def cosine_similarity(v1, v2):
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)

    if norm_v1 == 0.0 or norm_v2 == 0.0:
        return 0.0

    return float(np.dot(v1, v2) / (norm_v1 * norm_v2))

def build_context_vector(context_tokens, word_indices, embeddings):
    vectors = []
    for token in context_tokens:
        if token in word_indices:
            index = word_indices[token]
            vectors.append(embeddings[index])

    if not vectors:
        return np.zeros(embeddings.shape[1], dtype=np.float64)

    return np.mean(vectors, axis=0)

def disambiguate_kanji(context_tokens, candidates, word_indices, embeddings):
    context_vector = build_context_vector(context_tokens, word_indices, embeddings)

    scores = {}
    for candidate in candidates:
        if candidate not in word_indices:
            scores[candidate] = 0.0
            continue

        candidate_vector = embeddings[word_indices[candidate]]
        scores[candidate] = cosine_similarity(context_vector, candidate_vector)

    best_candidate = max(scores, key=scores.get)
    return best_candidate, scores

def input_target_kanji():
    while True:
        user_input = input("Enter a single kanji character (e.g. 消; ensure that the kanji appears in the sentence EXACTLY once): ").strip()

        if len(user_input) != 1:
            print("Please only input one character :(\n")
            continue

        if not ("\u4e00" <= user_input <= "\u9faf"):
            print(f"'{user_input}' is not a standard kanji character :(\n")
            continue

        return user_input

def input_japanese_sentence():
    while True:
        user_input = input("\nEnter a Japanese sentence (must ONLY contain hiragana, katakana, and kanji): ").strip()

        if len(user_input) == 0:
            print("Please enter a sentence :(\n")
            continue

        for char in user_input:
            is_hiragana = "\u3040" <= char <= "\u309f"
            is_katakana = "\u30a0" <= char <= "\u30ff"
            is_kanji    = "\u4e00" <= char <= "\u9faf"

            if not (is_hiragana or is_katakana or is_kanji):
                print("The sentence you've entered contains invalid characters :(\n")
                continue

        return user_input

def extract_context_tokens(sentence, kanji):
    target_lemma = None
    context_tokens = []
    for token in tagger(sentence):
        surface = token.surface
        pos1 = token.feature.pos1
        lemma = token.feature.lemma or surface

        if pos1 in STOPWORD_TAGS or not surface.strip():
            continue

        if kanji in surface:
            target_lemma = lemma
            continue

        context_tokens.append(lemma)

    return target_lemma, context_tokens

def get_candidate_readings(target_kanji, vocabulary):
    candidates = []
    for word in vocabulary:
        if "_" in word:
            lemma = word.split("_", 1)[0]
            if target_kanji in lemma:
                candidates.append(word)

    return candidates

def format_reading(token_string):
    lemma, pron = token_string.split("_", 1)
    return f"{pron} (from {lemma})"

target_sentence = input_japanese_sentence()

while True:
    target_kanji = input_target_kanji()
    count = target_sentence.count(target_kanji)

    if count == 1:
        break
    elif count == 0:
        print(f"'{target_kanji}' does not appear in your sentence :(")
    else:
        print(f"'{target_kanji}' appears more than once in your sentence :(")

print("\nLoading and tokenizing the corpus...")
sentences, word_counts = tokenize(CORPUS_PATH, target_kanji)
vocabulary = sorted([word for word, count in word_counts.items() if count >= MIN_FREQUENCY])
word_indices = {word: index for index, word in enumerate(vocabulary)}

print("Building cooccurence matrix...")
cooccurence_matrix = build_cooccurence(sentences, word_indices, WINDOW_SIZE)
print("Applying PPMI...")
ppmi_matrix = apply_ppmi(cooccurence_matrix)
print("Applying SVD...")
embeddings = apply_truncated_svd(ppmi_matrix, MAX_RANK)

target_lemma, context_tokens = extract_context_tokens(target_sentence, target_kanji)
candidates = get_candidate_readings(target_kanji, vocabulary) if target_lemma else []

print(f"\nExact lemma in sentence: {target_lemma}")
print(f"Context tokens: {context_tokens}")
print(f"Candidate readings found: {candidates}\n")

if not candidates:
    print(f"The kanji {target_kanji} did not appear at least {MIN_FREQUENCY} times in the corpus :(")
elif not context_tokens:
    print("No usable context tokens were found in the sentence you gave :(")
else:
    best_candidate, scores = disambiguate_kanji(context_tokens, candidates, word_indices, embeddings)
    sorted_candidates = sorted(scores, key=scores.get, reverse=True)

    print(f"Predicted reading for kanji {target_kanji}: {format_reading(best_candidate)}")

    if target_kanji != target_lemma:
        lemma_prefix = f"{target_lemma}_"
        best_lemma_candidate = None
        for candidate in sorted_candidates:
            if candidate.startswith(lemma_prefix):
                best_lemma_candidate = candidate
                break

        if best_lemma_candidate:
            print(f"Predicted reading for lemma {target_lemma}: {format_reading(best_lemma_candidate)}")
        else:
            print(f"Predicted reading for lemma {target_lemma}: (not found in corpus)")

    print("Scores:")
    
    for cand in sorted_candidates:
        score = scores[cand]
        print(f"{format_reading(cand)}: {score:.4f}")