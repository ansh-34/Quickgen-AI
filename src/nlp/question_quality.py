"""Linguistic Question Quality & Answer-Question Consistency Validators.

Shared stateless validation utilities used by Phase 2 (`inference.py`) during
question scoring/regeneration and Phase 3 (`mcq_validator.py`) during final MCQ audit:
- Detects malformed questions, incomplete fragments, and colon-title artifacts (`"QuizGen AI: What?"`)
- Detects awkward repeated WH-word interrogative slots (`"What ... what percentage?"`)
- Verifies answer-question semantic & multi-clause consistency (rejects subject/clause swaps such
  as asking about protons when the supplied answer belongs to electrons)
- Verifies question answerability and lexical/predicative grounding in the context
"""

from typing import List, Optional, Set, Tuple
import difflib
import re
import unicodedata

from src.config import SPACY_MODEL

BOILERPLATE_LINE_PATTERNS = re.compile(
    r"^(?:https?://|www\.|copyright\b|all rights reserved\b|"
    r"table of contents\b|references\b|bibliography\b|acknowledg(?:e)?ments?\b|"
    r"author\s*:|instructor\s*:|date\s*:|course\s*:|"
    r"in this (?:lecture|chapter|section|module),?\s+we\b|"
    r"see (?:figure|table|section|chapter)\s+\d+|"
    r"thank you\W*$|questions\??$)",
    re.IGNORECASE,
)

PAGE_NUMBER_PATTERN = re.compile(
    r"^(?:page\s*\d+(?:\s*(?:of|/)\s*\d+)?|\d+\s*/\s*\d+|-\s*\d+\s*-|[ivxlcdm]+\.?)$",
    re.IGNORECASE,
)

SECTION_HEADING_PREFIX = re.compile(
    r"^(?:chapter|section|unit|module|part|lecture|appendix|lesson|topic)\s+"
    r"(?:\d+(?:\.\d+)*|[ivxlcdm]+)\b[:.\-\s]*",
    re.IGNORECASE,
)

KNOWN_VALID_WORD_SUFFIXES = ("s", "es", "ed", "d", "ing", "er", "ers", "ly", "ies", "ied")

WH_WORDS = {"what", "which", "who", "whom", "whose", "why", "where", "when", "how"}
AUX_OR_IMP_STARTERS = {
    "is", "are", "was", "were", "do", "does", "did",
    "can", "could", "will", "would", "should", "may",
    "name", "identify", "describe", "explain", "state", "define", "list",
}
QUESTION_STARTER_WORDS = WH_WORDS | AUX_OR_IMP_STARTERS

COMMON_CONTENT_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "have", "has", "had", "can", "could", "will", "would",
    "should", "may", "might", "must", "shall",
    "of", "in", "on", "at", "to", "for", "from", "by", "with", "about", "as",
    "into", "like", "through", "after", "over", "between", "out", "against",
    "during", "without", "before", "under", "around", "among", "inside",
    "and", "or", "but", "whereas", "while", "although", "though", "however",
    "that", "this", "these", "those", "it", "its", "they", "their", "them",
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "called", "known", "named", "term", "type", "kind", "form", "make", "makes",
    "also", "very", "more", "most", "some", "many", "such", "than", "only",
}

FALLBACK_VERBS = {
    "is", "are", "was", "were", "be", "been", "being", "am",
    "do", "does", "did", "have", "has", "had",
    "can", "could", "will", "would", "shall", "should", "may", "might", "must",
    "use", "uses", "used", "make", "makes", "made", "form", "forms", "formed",
    "carry", "carries", "carried", "occur", "occurs", "occurred",
    "produce", "produces", "produced", "generate", "generates", "generated",
    "convert", "converts", "converted", "enable", "enables", "enabled",
    "allow", "allows", "allowed", "require", "requires", "required",
    "contain", "contains", "contained", "publish", "published",
    "invent", "invented", "discover", "discovered", "propose", "proposed",
    "orbit", "orbits", "orbited", "keep", "keeps", "kept",
    "divide", "divided", "increase", "increases", "increased",
    "provide", "provides", "provided", "explain", "explains", "explained",
    "state", "states", "stated", "cause", "causes", "caused",
    "move", "moves", "moved", "absorb", "absorbs", "absorbed",
    "utilize", "utilizes", "utilized", "analyze", "analyzes", "analyzed",
    "learn", "learns", "learned", "store", "stores", "stored",
}

_shared_spacy_nlp = None


def get_shared_spacy():
    """Lazy-loads local spaCy model without triggering downloads."""
    global _shared_spacy_nlp
    if _shared_spacy_nlp is not None:
        return _shared_spacy_nlp
    try:
        import spacy

        _shared_spacy_nlp = spacy.load(SPACY_MODEL)
    except Exception:
        _shared_spacy_nlp = False
    return _shared_spacy_nlp


def _token_stem(word: str) -> str:
    """Lightweight inflection normalization (electrons -> electron, carries -> carry)."""
    w = word.lower().strip()
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("es") and not w.endswith(("ses", "xes", "zes", "ches", "shes")) and len(w) > 4:
        return w[:-1]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")) and len(w) > 3:
        return w[:-1]
    return w


def _content_tokens(text: str, extra_exclude: Optional[Set[str]] = None) -> Set[str]:
    """Extracts normalized, lightly stemmed content words."""
    excl = COMMON_CONTENT_STOPWORDS | (extra_exclude or set())
    raw = re.findall(r"[A-Za-z0-9]+", (text or "").lower())
    out: Set[str] = set()
    for tok in raw:
        if tok in excl:
            continue
        if len(tok) < 3 and not tok.isdigit():
            continue
        out.add(_token_stem(tok))
    return out


def has_finite_verb(text: str) -> bool:
    """Checks whether text contains at least one verb or auxiliary predicate."""
    clean = (text or "").strip()
    if not clean:
        return False

    nlp = get_shared_spacy()
    if nlp and "tagger" in nlp.pipe_names or (nlp and "morphologizer" in nlp.pipe_names):
        doc = nlp(clean)
        # Finite verbs or auxiliaries (exclude title-cased proper nouns like "Computing Machinery")
        for tok in doc:
            if tok.pos_ in ("VERB", "AUX") and not (
                tok.is_title and tok.tag_ in ("NNP", "NNPS", "VBG") and tok.dep_ in ("compound", "nsubj", "pobj", "ROOT")
                and not any(t.dep_ in ("nsubj", "nsubjpass", "aux", "auxpass", "cop") for t in doc)
            ):
                return True
        return any(tok.pos_ == "AUX" for tok in doc)

    words = set(re.findall(r"[a-z]+", clean.lower()))
    return bool(words.intersection(FALLBACK_VERBS))


def is_heading_or_non_educational_line(text: str) -> bool:
    """Identifies standalone document titles, chapter/section headings, page numbers, and boilerplate."""
    s_clean = (text or "").strip()
    if not s_clean:
        return True
    if PAGE_NUMBER_PATTERN.match(s_clean) or BOILERPLATE_LINE_PATTERNS.search(s_clean):
        return True

    words = re.findall(r"\b[A-Za-z0-9_-]+\b", s_clean)
    alpha_words = [w for w in words if re.search(r"[A-Za-z]", w)]
    if len(alpha_words) < 4:
        return True

    # ALL-CAPS banners/headings
    alpha_chars = [c for c in s_clean if c.isalpha()]
    if alpha_chars and (sum(c.isupper() for c in alpha_chars) / len(alpha_chars)) > 0.85:
        return True

    # Non-verbal fragments / headings without a finite predicate verb
    if not has_finite_verb(s_clean):
        return True

    # Explicit heading prefix ("Chapter 3: ...", "Section 2.1 ...") unless colon RHS has prose verb
    if SECTION_HEADING_PREFIX.match(s_clean):
        if ":" not in s_clean:
            return len(alpha_words) <= 10
        _, _, after_colon = s_clean.partition(":")
        if not has_finite_verb(after_colon):
            return True

    # Short colon-separated title lines lacking verbal clauses on both sides
    if ":" in s_clean and len(words) <= 12:
        before_colon, _, after_colon = s_clean.partition(":")
        if not has_finite_verb(before_colon) and not has_finite_verb(after_colon):
            return True

    return False


def _edit_distance(a: str, b: str) -> int:
    """Computes Damerau-Levenshtein distance between two lowercase strings."""
    la, lb = len(a), len(b)
    if a == b:
        return 0
    if abs(la - lb) > 3:
        return abs(la - lb)
    dp = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        dp[i][0] = i
    for j in range(lb + 1):
        dp[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                dp[i][j] = min(dp[i][j], dp[i - 2][j - 2] + cost)
    return dp[la][lb]


def find_misspelled_context_terms(question: str, context: str) -> List[Tuple[str, str]]:
    """Detects near-miss technical term typos (including accented corruptions) against `context`."""
    def _fold_ascii(word: str) -> str:
        return unicodedata.normalize("NFKD", word).encode("ascii", "ignore").decode("ascii").lower()

    raw_q_words = re.findall(r"[^\W\d_]{6,}", (question or "").lower())
    raw_ctx_words = re.findall(r"[^\W\d_]{6,}", (context or "").lower())
    ctx_words = {_fold_ascii(w) for w in raw_ctx_words if _fold_ascii(w)}
    if not raw_q_words or not ctx_words:
        return []

    ctx_stems = {_token_stem(w) for w in ctx_words}
    wn_corpus = None
    try:
        from nltk.corpus import wordnet as wn
        wn.synsets("science")
        wn_corpus = wn
    except Exception:
        wn_corpus = None

    mismatches: List[Tuple[str, str]] = []
    for raw_qw in raw_q_words:
        qw = _fold_ascii(raw_qw)
        if not qw or qw in COMMON_CONTENT_STOPWORDS:
            continue
        if raw_qw == qw and (qw in ctx_words or _token_stem(qw) in ctx_stems):
            continue
        # Skip genuine English words recognized by WordNet (unless corrupted with non-ASCII diacritics)
        if raw_qw == qw and wn_corpus is not None and wn_corpus.synsets(qw):
            continue
        for cw in sorted(ctx_words):
            if qw[:3] != cw[:3]:
                continue
            # Catch accented SentencePiece corruptions or truncated long technical prefixes (e.g. 'asthènes' vs 'asthenosphere')
            if raw_qw != qw and (qw[:4] == cw[:4] or cw.startswith(qw[:5])):
                mismatches.append((raw_qw, cw))
                break
            if len(cw) >= 9 and len(qw) >= 6 and qw[:5] == cw[:5] and abs(len(qw) - len(cw)) <= 6:
                mismatches.append((raw_qw, cw))
                break
            if abs(len(qw) - len(cw)) > 2:
                continue
            # Ignore regular morphological inflection/derivation differences when ASCII matches cleanly
            if raw_qw == qw and any(qw == cw + suf or cw == qw + suf for suf in KNOWN_VALID_WORD_SUFFIXES):
                continue
            dist = _edit_distance(qw, cw)
            max_dist = 3 if len(cw) >= 10 and difflib.SequenceMatcher(None, qw, cw).ratio() >= 0.78 else 2
            if 1 <= dist <= max_dist:
                mismatches.append((raw_qw, cw))
                break

    return mismatches


def has_unrelated_or_excessive_clause(
    question: str,
    answer: str,
    context: str,
) -> Tuple[bool, str]:
    """Detects questions that copy an unrelated trailing non-answer clause or multiple sentences."""
    q_clean = (question or "").strip()
    ctx_clean = (context or "").strip()
    ans_clean = (answer or "").strip()
    if not q_clean or not ctx_clean:
        return False, ""

    # Multiple sentences crammed into a single question stem (excluding initials/decimals)
    internal_sents = re.split(r"(?<=[.!?])\s+(?=[A-Z])", q_clean)
    if len(internal_sents) >= 2:
        return True, f"Question contains multiple sentences instead of a concise question ('{q_clean[:70]}')."

    clauses = split_context_clauses(ctx_clean)
    if len(clauses) < 2 or not ans_clean:
        return False, ""

    ans_tokens = _content_tokens(ans_clean)
    ans_clauses = [c for c in clauses if _clause_contains_answer(c, ans_clean)]
    other_clauses = [c for c in clauses if not _clause_contains_answer(c, ans_clean)]
    if not ans_clauses or not other_clauses:
        return False, ""

    ans_clause_all = set()
    for c in ans_clauses:
        ans_clause_all |= _content_tokens(c)
    other_clause_tokens = set()
    for c in other_clauses:
        other_clause_tokens |= _content_tokens(c)
    exclusive_other = other_clause_tokens - ans_clause_all - ans_tokens

    # Inspect trailing coordinated/subordinate clauses occurring AFTER a complete WH-question clause
    split_q = re.split(
        r",\s+(?=(?:and|while|whereas|but)\b)|\s*;\s+",
        q_clean,
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    if len(split_q) == 2:
        head_q, tail_q = split_q[0].strip(), split_q[1].strip()
        head_words = re.findall(r"[A-Za-z0-9']+", head_q.lower())
        head_has_wh = bool(head_words) and (
            head_words[0] in QUESTION_STARTER_WORDS or any(w in WH_WORDS for w in head_words)
        )
        tail_has_wh = any(re.search(r"\b" + w + r"\b", tail_q.lower()) for w in WH_WORDS)
        tail_other_hits = _content_tokens(tail_q).intersection(exclusive_other)
        if head_has_wh and not tail_has_wh and has_finite_verb(head_q) and has_finite_verb(tail_q) and len(tail_other_hits) >= 3:
            return (
                True,
                f"Question copies an unrelated trailing clause ('{tail_q[:60]}') outside the target answer clause.",
            )

    return False, ""


def has_repeated_wh_words(question: str) -> bool:
    """Detects duplicate interrogative WH-slots such as 'What makes up about what percentage ...?'."""
    q_clean = (question or "").strip()
    if not q_clean:
        return False

    q_words = re.findall(r"[A-Za-z0-9']+", q_clean.lower())
    if not q_words or q_words[0] not in WH_WORDS:
        return False

    # Strip first WH-word and inspect the remainder (excluding ", which/where ..." relative clauses)
    rest = re.sub(r"^\s*" + re.escape(q_words[0]) + r"\b", "", q_clean, flags=re.IGNORECASE).strip()
    rest_no_rel = re.sub(r",\s*(?:which|who|whom|whose|where)\b[^?]*", "", rest, flags=re.IGNORECASE)

    # Pattern 1: explicit second interrogative noun phrase ("what percentage", "what kind", "in what year")
    if re.search(
        r"\b(?:what|which)\s+(?:percentage|percent|kind|type|sort|year|time|part|"
        r"fraction|amount|number|unit|form|element|gas|planet|scientist|person|city|country|university)\b",
        rest_no_rel,
        re.IGNORECASE,
    ):
        return True

    # Pattern 2: trailing bare interrogative slot at sentence end ("Who invented what?")
    if re.search(
        r"\b(?:what|who|whom|which|where|when)\s*\??$",
        rest_no_rel,
        re.IGNORECASE,
    ):
        return True

    # Pattern 3: mid-sentence verb/prep + interrogative pronoun NOT starting a free relative ("what it does")
    if re.search(
        r"\b(?:is|are|was|were|called|named|by|for|in|at|on|to|from|through|using)\s+"
        r"(?:what|who|whom|which)\b(?!\s+(?:it|they|he|she|we|you)\s+\w+)",
        rest_no_rel,
        re.IGNORECASE,
    ):
        # Allow legitimate formal relative constructions like "process in which plants convert..."
        if not re.search(r"\b(?:way|process|manner|method|extent|degree|context|case|system)\s+in\s+which\b", rest_no_rel, re.IGNORECASE):
            # Also allow "that in which ..." / prep + which + clause with subject+verb
            if not re.search(r"\b(?:in|by|through|on|at|from|with|during)\s+which\s+[A-Za-z]+\s+[A-Za-z]+", rest_no_rel, re.IGNORECASE):
                return True

    return False


def is_title_or_malformed_question(question: str) -> Tuple[bool, str]:
    """Detects document-title pseudo-questions, incomplete stems, or repeated WH-words."""
    q_clean = (question or "").strip()
    if not q_clean:
        return True, "Question stem is empty."

    q_words = re.findall(r"[A-Za-z0-9']+", q_clean.lower())
    if len(q_clean) < 8 or len(q_words) < 3:
        return True, "Question stem is too short (< 8 characters or < 3 words)."

    # Check 1: Unbalanced parentheses or double quotes
    if q_clean.count("(") != q_clean.count(")"):
        return True, "Question contains unbalanced parentheses."
    if q_clean.count('"') % 2 != 0:
        return True, "Question contains unbalanced quotation marks."

    # Check 2: Document/section title followed by 'What?' e.g. 'QuizGen AI: What?' or 'Chapter 1: Intro?'
    if re.match(r"^[^?:]{2,80}:\s*(?:what|who|whom|whose|which|where|when|how)\b\W*$", q_clean, re.IGNORECASE):
        return True, f"Question appears to be a document or section title artifact ('{q_clean}')."

    if ":" in q_clean:
        prefix, _, suffix = q_clean.partition(":")
        suffix_words = re.findall(r"[A-Za-z0-9']+", suffix)
        if len(suffix_words) <= 2 and re.match(
            r"^(?:chapter|section|unit|module|part|lecture|quizgen|notes|overview|introduction)\b",
            prefix.strip(),
            re.IGNORECASE,
        ):
            return True, f"Question appears to be a heading fragment ('{q_clean}')."

    # Check 3: Incomplete trailing dangling determiner or conjunction (e.g., 'What is the?')
    if re.search(r"\b(?:the|a|an|and|or|but|because|than)\s*\??$", q_clean, re.IGNORECASE):
        return True, f"Question appears incomplete with a dangling trailing word ('{q_clean}')."

    # Check 4: Awkward repeated WH-words
    if has_repeated_wh_words(q_clean):
        return True, f"Question contains repeated or awkward WH-words ('{q_clean}')."

    # Check 5: No finite verb/auxiliary in question stem (e.g., pure title/noun-phrase + '?')
    if not has_finite_verb(q_clean):
        return True, f"Question lacks a main verb predicate and is not a valid question ('{q_clean}')."

    return False, ""


def split_context_clauses(context: str) -> List[str]:
    """Splits a passage into sentences and contrastive/independent clauses."""
    clean = " ".join((context or "").strip().split())
    if not clean:
        return []

    # Step 1: sentence & semicolon boundaries
    raw_segments = re.split(r"(?<=[.!?])\s+|;\s+", clean)
    clauses: List[str] = []

    for seg in raw_segments:
        seg = seg.strip()
        if not seg:
            continue
        # Step 2: contrastive subordinators/coordinators (whereas, while, although, but, however, yet)
        sub_parts = re.split(
            r",?\s+\b(?:whereas|although|however|nevertheless|conversely|on the other hand)\b\s+|"
            r",\s+\b(?:while|but|yet)\b\s+",
            seg,
            flags=re.IGNORECASE,
        )
        for sp in sub_parts:
            sp = sp.strip()
            if not sp:
                continue
            # Step 3: coordinated ", and <new clause>" if both halves look clausal
            and_match = re.search(r",\s+and\s+", sp, re.IGNORECASE)
            if and_match:
                left = sp[:and_match.start()].strip()
                right = sp[and_match.end():].strip()
                if (
                    len(left.split()) >= 4
                    and len(right.split()) >= 4
                    and has_finite_verb(left)
                    and has_finite_verb(right)
                ):
                    clauses.extend([left, right])
                    continue
            clauses.append(sp)

    return clauses if clauses else [clean]


def build_focused_clause_context(context: str, answer: str) -> str:
    """Narrows a multi-sentence or contrastive passage down to the clause containing `answer`."""
    ctx_clean = (context or "").strip()
    ans_clean = (answer or "").strip()
    if not ctx_clean or not ans_clean:
        return ctx_clean

    ans_low = ans_clean.lower()
    clauses = split_context_clauses(ctx_clean)
    matching_clauses = [
        c for c in clauses
        if re.search(r"\b" + re.escape(ans_low) + r"\b", c.lower()) or ans_low in c.lower()
    ]

    if matching_clauses:
        focused = matching_clauses[0].strip()
    else:
        sents = re.split(r"(?<=[.!?])\s+", ctx_clean)
        ans_tokens = _content_tokens(ans_clean)
        matching_sents = [s for s in sents if ans_tokens and ans_tokens.issubset(_content_tokens(s))]
        focused = matching_sents[0].strip() if matching_sents else ctx_clean

    # Remove leading figure tags or dangling leading conjunctions
    focused = re.sub(r"^Figure\s+\d+(?:\.\d+)?\s+", "", focused, flags=re.IGNORECASE).strip()
    focused = re.sub(r"^(?:and|while|whereas|but|yet)\s+", "", focused, flags=re.IGNORECASE).strip()

    # Strip trailing non-restrictive ", which ..." clause if answer isn't inside it
    m_which = re.search(r",\s+which\b.*$", focused, re.IGNORECASE)
    if m_which and ans_low not in m_which.group(0).lower():
        focused = focused[:m_which.start()].strip()

    if focused and not focused.endswith((".", "!", "?")):
        focused += "."
    return focused or ctx_clean


def _clause_contains_answer(clause: str, answer: str) -> bool:
    """Checks whether a specific clause explicitly contains the target answer."""
    c_low = " ".join(re.sub(r"[^\w\s-]", " ", clause.lower()).split())
    a_low = " ".join(re.sub(r"[^\w\s-]", " ", answer.lower()).split())
    if not a_low:
        return False
    if re.search(r"\b" + re.escape(a_low) + r"\b", c_low):
        return True
    ans_toks = _content_tokens(a_low)
    return bool(ans_toks) and ans_toks.issubset(_content_tokens(c_low))


def check_answer_question_consistency(
    question: str,
    answer: str,
    context: str,
) -> Tuple[bool, str]:
    """Verifies that `question` genuinely targets `answer` in `context` (slot & clause alignment).

    Detects:
    1. Multi-clause / multi-sentence factual mismatches where the question anchors on
       entities/modifiers exclusive to a non-answer clause (e.g. asking about 'protons'
       when the answer 'negative electric charge' belongs to the 'electrons' clause).
    2. Interrogative slot-type incompatibilities (e.g., 'When ...?' for a non-date object,
       'How many/What percentage?' for a person/organization, 'Who ...?' for a percentage).
    3. Unanswerable questions whose content words do not map to the answer-bearing context.
    """
    q_clean = (question or "").strip()
    ans_clean = (answer or "").strip()
    ctx_clean = (context or "").strip()

    if not q_clean or not ans_clean or not ctx_clean:
        return False, "Missing question, answer, or context for consistency validation."

    ans_tokens = _content_tokens(ans_clean)
    q_tokens = _content_tokens(q_clean)
    ctx_tokens = _content_tokens(ctx_clean)

    # 1. Misspelled technical term check & Context Answerability
    typos = find_misspelled_context_terms(q_clean, ctx_clean)
    if typos:
        wrong, right = typos[0]
        return (
            False,
            f"Question contains a misspelled/corrupted technical term '{wrong}' (expected '{right}').",
        )

    excessive, excessive_reason = has_unrelated_or_excessive_clause(q_clean, ans_clean, ctx_clean)
    if excessive:
        return False, excessive_reason

    # Context Answerability: question content words must overlap meaningfully with context
    if q_tokens:
        overlap = len(q_tokens.intersection(ctx_tokens))
        overlap_ratio = overlap / len(q_tokens)
        if overlap == 0 or (len(q_tokens) >= 3 and overlap_ratio < 0.25):
            return (
                False,
                "Question cannot be reasonably answered from the supplied context (insufficient lexical grounding).",
            )

    # 2. Interrogative slot vs. answer surface/semantic compatibility
    has_digit = bool(re.search(r"\d", ans_clean))
    has_quant_word = bool(
        re.search(
            r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|million|billion|"
            r"percent|percentage|half|quarter|third|double|triple|all|most|many|few|less|more|high|low|"
            r"greater|smaller|positive|negative|neutral)\b",
            ans_clean,
            re.IGNORECASE,
        )
    )
    has_date_word = bool(
        re.search(
            r"\b(?:1[0-9]{3}|20[0-9]{2}|january|february|march|april|may|june|july|august|"
            r"september|october|november|december|century|decade|era|year|day|month|bc|ad)\b",
            ans_clean,
            re.IGNORECASE,
        )
    )

    if re.search(r"^(?:when|in what year|during what year)\b", q_clean, re.IGNORECASE) or re.search(
        r"\b(?:in|during)\s+what\s+year\??$", q_clean, re.IGNORECASE
    ):
        if not has_date_word and not re.fullmatch(r"\d{3,4}s?", ans_clean):
            return False, f"Temporal question ('When/what year') mismatches non-date answer '{ans_clean}'."

    if re.search(r"^(?:how many|how much|what percentage|what percent)\b", q_clean, re.IGNORECASE):
        if not (has_digit or has_quant_word):
            return False, f"Quantitative question mismatches non-quantitative answer '{ans_clean}'."

    if re.match(r"^who\b", q_clean, re.IGNORECASE):
        if re.fullmatch(r"(?:about\s+|approximately\s+|less\s+than\s+)?\d+(?:\.\d+)?(?:\s*(?:%|percent|km|m|kg|days|years|degrees|celsius|c|f))?", ans_clean, re.IGNORECASE):
            return False, f"Person question ('Who') mismatches numeric/measurement answer '{ans_clean}'."

    if re.match(r"^where\b", q_clean, re.IGNORECASE):
        if re.fullmatch(r"\d{4}s?|\d+(?:\.\d+)?(?:\s*(?:%|percent))?", ans_clean, re.IGNORECASE):
            return False, f"Location question ('Where') mismatches numeric/year answer '{ans_clean}'."

    # 3. Multi-clause / multi-sentence factual clause consistency check
    clauses = split_context_clauses(ctx_clean)
    if len(clauses) >= 2:
        ans_clauses = [c for c in clauses if _clause_contains_answer(c, ans_clean)]
        other_clauses = [c for c in clauses if not _clause_contains_answer(c, ans_clean)]

        if ans_clauses and other_clauses:
            ans_clause_all = set()
            for c in ans_clauses:
                ans_clause_all |= _content_tokens(c)
            # Exclude answer tokens when comparing *clues* available in the answer clause
            ans_clause_clues = ans_clause_all - ans_tokens

            other_clause_tokens = set()
            for c in other_clauses:
                other_clause_tokens |= _content_tokens(c)

            exclusive_ans_clues = ans_clause_clues - other_clause_tokens
            exclusive_other_tokens = other_clause_tokens - ans_clause_all - ans_tokens

            # Extract focus tokens from the main WH-bearing clause of the question (ignore background framing before comma)
            q_focus_text = q_clean
            if "," in q_clean:
                q_parts = [p.strip() for p in q_clean.split(",") if p.strip()]
                wh_parts = [
                    p for p in q_parts
                    if any(re.search(r"\b" + w + r"\b", p.lower()) for w in WH_WORDS)
                ]
                if wh_parts:
                    q_focus_text = wh_parts[-1]
            q_focus_tokens = _content_tokens(q_focus_text)

            q_from_other_only = q_focus_tokens.intersection(exclusive_other_tokens)
            q_from_ans_only = q_focus_tokens.intersection(exclusive_ans_clues)

            # Failure signature: question's WH-focus relies on entity/modifier tokens exclusive
            # to a NON-answer clause, while omitting identifying tokens exclusive to the answer clause.
            if q_from_other_only and exclusive_ans_clues and not q_from_ans_only:
                return (
                    False,
                    "Answer-question factual mismatch: question targets "
                    f"{sorted(q_from_other_only)} from a different clause rather than "
                    f"the '{ans_clean}' clause ({sorted(exclusive_ans_clues)}).",
                )

    return True, ""
