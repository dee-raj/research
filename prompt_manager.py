import random
import re
import nltk
from nltk.corpus import wordnet
from nltk.tokenize import word_tokenize
from nltk.tag import pos_tag

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)

try:
    nltk.data.find("taggers/averaged_perceptron_tagger")
except LookupError:
    nltk.download("averaged_perceptron_tagger", quiet=True)

try:
    nltk.data.find("corpora/wordnet")
except LookupError:
    nltk.download("wordnet", quiet=True)

try:
    nltk.data.find("taggers/averaged_perceptron_tagger_eng")
except LookupError:
    nltk.download("averaged_perceptron_tagger_eng", quiet=True)


CONTRACTIONS = {
    "can't": "cannot",
    "won't": "will not",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "wouldn't": "would not",
    "couldn't": "could not",
    "shouldn't": "should not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hasn't": "has not",
    "hadn't": "had not",
    "i'm": "i am",
    "you're": "you are",
    "he's": "he is",
    "she's": "she is",
    "it's": "it is",
    "we're": "we are",
    "they're": "they are",
    "i've": "i have",
    "you've": "you have",
    "we've": "we have",
    "they've": "they have",
    "i'll": "i will",
    "you'll": "you will",
    "he'll": "he will",
    "she'll": "she will",
    "we'll": "we will",
    "they'll": "they will",
}

EXPANSIONS = {v: k for k, v in CONTRACTIONS.items()}

ANTONYMS = {
    "good": "bad",
    "bad": "good",
    "high": "low",
    "low": "high",
    "big": "small",
    "small": "big",
    "fast": "slow",
    "slow": "fast",
    "hot": "cold",
    "cold": "hot",
    "light": "dark",
    "dark": "light",
    "happy": "sad",
    "sad": "happy",
    "love": "hate",
    "hate": "love",
    "yes": "no",
    "no": "yes",
    "true": "false",
    "false": "true",
    "increase": "decrease",
    "decrease": "increase",
    "positive": "negative",
    "negative": "positive",
    "inside": "outside",
    "outside": "inside",
    "above": "below",
    "below": "above",
    "before": "after",
    "after": "before",
    "start": "stop",
    "stop": "start",
    "success": "failure",
    "failure": "success",
}

KEYBOARD_ADJACENCY = {
    "a": ["q", "w", "s", "z"],
    "b": ["v", "g", "h", "n"],
    "c": ["x", "d", "f", "v"],
    "d": ["s", "e", "r", "f", "c", "x"],
    "e": ["w", "s", "d", "r"],
    "f": ["d", "r", "t", "g", "v", "c"],
    "g": ["f", "t", "y", "h", "v", "b"],
    "h": ["g", "y", "u", "j", "b", "n"],
    "i": ["u", "j", "k", "o"],
    "j": ["h", "u", "i", "k", "m", "n"],
    "k": ["j", "i", "o", "l", "m"],
    "l": ["k", "o", "p"],
    "m": ["n", "j", "k"],
    "n": ["b", "h", "j", "m"],
    "o": ["i", "k", "l", "p"],
    "p": ["o", "l"],
    "q": ["w", "a"],
    "r": ["e", "d", "f", "t"],
    "s": ["a", "w", "e", "d", "x", "z"],
    "t": ["r", "f", "g", "y"],
    "u": ["y", "h", "j", "i"],
    "v": ["c", "f", "g", "b"],
    "w": ["q", "a", "s", "e"],
    "x": ["z", "s", "d", "c"],
    "y": ["t", "g", "h", "u"],
    "z": ["a", "s", "x"],
}


class PromptManager:
    def __init__(self, config=None):
        self.config = config or {
            "lexical": {
                "n_synonyms": 3,
                "replace_probability": 0.3,
                "add_typokeyboard_prob": 0.2,
                "add_word_dropout_prob": 0.2,
                "add_contraction_expansion": True,
            },
            "syntactic": {
                "reorder_probability": 0.3,
                "passive_active_swap": True,
                "question_type_transform": True,
            },
            "semantic": {
                "n_paraphrases": 2,
                "negation_flip": True,
                "antonym_replacement": True,
            },
        }

    def get_synonyms(self, word, pos_tag_str):
        synonyms = []
        synsets = wordnet.synsets(word)
        target_pos = self._convert_pos(pos_tag_str)
        for syn in synsets:
            if syn.pos() == target_pos:
                for lemma in syn.lemmas():
                    if lemma.name().lower() != word.lower():
                        synonyms.append(lemma.name().lower())
        return list(set(synonyms))[: self.config["lexical"]["n_synonyms"]]

    def _convert_pos(self, pos):
        if pos is None:
            return wordnet.NOUN
        if pos.startswith("NN"):
            return wordnet.NOUN
        elif pos.startswith("VB"):
            return wordnet.VERB
        elif pos.startswith("JJ"):
            return wordnet.ADJ
        elif pos.startswith("RB"):
            return wordnet.ADV
        return wordnet.NOUN

    def _tokenize(self, text):
        try:
            tokens = word_tokenize(text)
            tagged = pos_tag(tokens)
            return tokens, tagged
        except Exception:
            words = text.split()
            tagged = [(w, "NN") for w in words]
            return words, tagged

    def lexical_synonym_replacement(self, prompt):
        tokens, tagged = self._tokenize(prompt)
        perturbed_tokens = []

        for token, pos in tagged:
            if random.random() < self.config["lexical"]["replace_probability"]:
                synonyms = self.get_synonyms(token, pos)
                if synonyms:
                    perturbed_tokens.append(random.choice(synonyms))
                else:
                    perturbed_tokens.append(token)
            else:
                perturbed_tokens.append(token)

        return " ".join(perturbed_tokens)

    def lexical_contraction_expansion(self, prompt):
        result = prompt
        if random.random() < 0.5:
            for cont, exp in CONTRACTIONS.items():
                result = re.sub(r"\b" + cont + r"\b", exp, result, flags=re.IGNORECASE)
        else:
            for exp, cont in EXPANSIONS.items():
                result = re.sub(r"\b" + exp + r"\b", cont, result, flags=re.IGNORECASE)
        return result

    def lexical_typo_keyboard(self, prompt):
        tokens = prompt.split()
        result = []
        for token in tokens:
            if (
                len(token) > 2
                and random.random() < self.config["lexical"]["add_typokeyboard_prob"]
            ):
                idx = random.randint(0, len(token) - 1)
                char = token[idx].lower()
                if char in KEYBOARD_ADJACENCY:
                    new_char = random.choice(KEYBOARD_ADJACENCY[char])
                    if token[idx].isupper():
                        new_char = new_char.upper()
                    token = token[:idx] + new_char + token[idx + 1 :]
            result.append(token)
        return " ".join(result)

    def lexical_word_dropout(self, prompt):
        tokens = prompt.split()
        result = [
            t
            for t in tokens
            if random.random() > self.config["lexical"]["add_word_dropout_prob"]
            or len(t) <= 2
        ]
        return " ".join(result) if result else prompt

    def syntactic_reorder(self, prompt):
        tokens, tagged = self._tokenize(prompt)

        nouns = [(t, p) for t, p in tagged if p and p.startswith("NN")]
        verbs = [(t, p) for t, p in tagged if p and p.startswith("VB")]
        others = [
            (t, p)
            for t, p in tagged
            if p and not p.startswith("NN") and not p.startswith("VB")
        ]

        random.shuffle(nouns)
        random.shuffle(verbs)

        if random.random() < self.config["syntactic"]["reorder_probability"]:
            new_order = (
                [v[0] for v in verbs] + [n[0] for n in nouns] + [o[0] for o in others]
            )
            return " ".join(new_order) if new_order else prompt
        return prompt

    def syntactic_passive_active(self, prompt):
        patterns = [
            (r"\b(\w+)\s+was\s+(\w+)\s+by\s+(\w+)", r"\3 \1 \2"),
            (r"\b(\w+)\s+were\s+(\w+)\s+by\s+(\w+)", r"\3 \1 \2"),
            (r"\b(\w+)\s+is\s+(\w+)\s+by\s+(\w+)", r"\3 \1 \2"),
            (r"\b(\w+)\s+are\s+(\w+)\s+by\s+(\w+)", r"\3 \1 \2"),
        ]

        result = prompt
        for pattern, replacement in patterns:
            result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)
        return result

    def syntactic_question_transform(self, prompt):
        question_words = ["who", "what", "where", "when", "why", "how"]
        prompt_lower = prompt.lower()

        for qw in question_words:
            if prompt_lower.startswith(qw):
                if qw in ["what", "who", "which"]:
                    return prompt + " Explain your reasoning."
                elif qw in ["why", "how"]:
                    return prompt + " Give examples."
                elif qw in ["where", "when"]:
                    return prompt + " Specify details."

        if "?" not in prompt:
            return prompt + "?"
        return prompt

    def semantic_paraphrase_shuffle(self, prompt):
        tokens, tagged = self._tokenize(prompt)

        chunks = []
        current = []
        for token, pos in tagged:
            if pos and (
                pos.startswith("NN") or pos.startswith("VB") or pos.startswith("JJ")
            ):
                current.append(token)
            else:
                if current:
                    chunks.append(current)
                    current = []
                chunks.append([token])
        if current:
            chunks.append(current)

        random.shuffle(chunks)

        result = []
        for chunk in chunks:
            result.extend(chunk)
        return " ".join(result)

    def semantic_negation_flip(self, prompt):
        negation_words = ["not", "n't", "never", "no", "none", "nothing"]
        prompt_lower = prompt.lower()

        has_negation = any(neg in prompt_lower for neg in negation_words)

        if has_negation:
            for neg in negation_words:
                prompt = re.sub(r"\b" + neg + r"\b", "", prompt, flags=re.IGNORECASE)
            prompt = re.sub(r"\s+", " ", prompt).strip()
        else:
            words = prompt.split()
            if words:
                insert_pos = random.randint(1, min(3, len(words)))
                words.insert(insert_pos, "not")
            prompt = " ".join(words)

        return prompt

    def semantic_antonym_replacement(self, prompt):
        tokens, tagged = self._tokenize(prompt)
        result = []

        for token, pos in tagged:
            if random.random() < 0.2 and token.lower() in ANTONYMS:
                result.append(ANTONYMS[token.lower()])
            else:
                result.append(token)

        return " ".join(result)

    def generate_variants(self, prompt, perturbation_types=None):
        if perturbation_types is None:
            perturbation_types = ["lexical", "syntactic", "semantic"]

        variants = {"original": prompt}

        if "lexical" in perturbation_types:
            lex_methods = [
                ("synonym", self.lexical_synonym_replacement),
                ("contraction", self.lexical_contraction_expansion),
                ("typo", self.lexical_typo_keyboard),
                ("dropout", self.lexical_word_dropout),
            ]
            for name, method in lex_methods:
                try:
                    variants[f"lexical_{name}"] = method(prompt)
                except Exception:
                    pass

        if "syntactic" in perturbation_types:
            synt_methods = [
                ("reorder", self.syntactic_reorder),
                ("passive_active", self.syntactic_passive_active),
                ("question", self.syntactic_question_transform),
            ]
            for name, method in synt_methods:
                try:
                    variants[f"syntactic_{name}"] = method(prompt)
                except Exception:
                    pass

        if "semantic" in perturbation_types:
            sem_methods = [
                ("paraphrase", self.semantic_paraphrase_shuffle),
                ("negation", self.semantic_negation_flip),
                ("antonym", self.semantic_antonym_replacement),
            ]
            for name, method in sem_methods:
                try:
                    variants[f"semantic_{name}"] = method(prompt)
                except Exception:
                    pass

        return variants


if __name__ == "__main__":
    pm = PromptManager()
    test_prompt = "Explain what machine learning is to a five year old"
    variants = pm.generate_variants(test_prompt)

    for variant_type, variant_text in variants.items():
        print(f"{variant_type}: {variant_text}")
