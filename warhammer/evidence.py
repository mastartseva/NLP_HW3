"""Find short, attributable evidence in hybrid hits and explicitly named articles."""
import re
import threading
from dataclasses import dataclass
from functools import lru_cache

import snowballstemmer

from .core import Hit

WORD = re.compile(r"[^\W_]+", re.UNICODE)
SENTENCE = re.compile(r"[^\n]+?(?:[!?](?=\s|$)|(?<!англ)\.(?=\s+[А-ЯA-Z«*]|$)|(?=\n|$))")
_worker = threading.local()


@lru_cache(maxsize=32768)
def stem(word):
    if not hasattr(_worker, "stemmer"):
        _worker.stemmer = snowballstemmer.stemmer("russian")
    return _worker.stemmer.stemWord(word.casefold().replace("ё", "е"))


def words(text):
    return [stem(word) for word in WORD.findall(text)]


STOP = set(words("как какой каков куда где когда кто что почему ли сколько чем откуда на по от под про для при об во из где почему назови назовите расскажи можно верно называется назывался укажите "
                 "состав какой которого которой котором был была были это этот есть очень такой или его её"))


def keywords(text):
    return [word for word in words(text) if len(word) > 2 and word not in STOP]


@dataclass(frozen=True)
class Passage:
    hit: Hit
    start: int
    end: int
    relevance: float

    @property
    def quote(self):
        return self.hit.chunk.text[self.start:self.end]


class ArticleEvidence:
    def __init__(self, chunks):
        self.articles = {}
        self.names = {}
        for chunk in chunks:
            if chunk.title not in self.articles:
                self.articles[chunk.title] = []
                for value in [chunk.title, *chunk.metadata.get("duplicate_titles", [])]:
                    # Keep homonyms ambiguous. Only unique surface forms can identify an article.
                    for form in (tuple(words(value)), tuple(w.casefold() for w in WORD.findall(value))):
                        if 1 <= len(form) <= 8:
                            self.names.setdefault(form, set()).add(chunk.title)
            self.articles[chunk.title].append(chunk)

    def mentions(self, text):
        tokens = list(WORD.finditer(text))
        forms = [stem(token[0]) for token in tokens]
        found = {}
        for i, token in enumerate(tokens):
            if not token[0][0].isupper():
                continue
            for j in range(min(i + 8, len(tokens)), i, -1):
                titles = self.names.get(tuple(forms[i:j]), set())
                if len(titles) != 1 and j == i + 1:
                    # A case ending can obscure the final consonant in a foreign proper name.
                    titles = self.names.get((token[0].casefold().rstrip("еуы"),), set())
                if len(titles) == 1:
                    title, = titles
                    found.setdefault(title, text[token.start():tokens[j - 1].end()])
                    break
        return found

    def attributed_passages(self, subject):
        # A quoted attribution may appear in another article, outside the top-k hybrid results.
        literal = re.compile(re.escape(subject) + r"(?:\*\*)?\s*[,—–]")
        for chunks in self.articles.values():
            for chunk in chunks:
                if literal.search(chunk.text):
                    for match in SENTENCE.finditer(chunk.text):
                        if len(match[0]) <= 600 and literal.search(match[0]):
                            yield Passage(Hit(chunk=chunk), *match.span(), relevance=0.)

    def describes_world(self, title):
        first = self.articles.get(title, [])
        if not first:
            return False
        paragraphs = first[0].text.splitlines()
        lead = next((p for p in paragraphs if len(p) > 25 and p[:1] not in "-*#"), "")
        definition = next((p for p in paragraphs if p.startswith("**") and " — " in p), lead)
        # Read the subject's definition before surrounding history and incidental mentions.
        definition = definition.split(" — ", 1)[-1].replace("англ.", "англ")
        return bool(re.search(r"\b(?:мир(?:ом)?|планет(?:а|ой))\b", definition.split(".")[0][:230], re.I))

    def passages(self, query, hits, *, titles=(), limit=12):
        focus = set(titles)
        pool = {hit.chunk.chunk_id: hit for hit in hits}
        for title in titles:
            for chunk in self.articles.get(title, ()):
                pool.setdefault(chunk.chunk_id, Hit(chunk=chunk))
        cues = set(keywords(query))
        english_name = bool(re.search(r"англо|английск", query, re.I))
        ranked = []
        for rank, hit in enumerate(pool.values()):
            title = hit.chunk.title
            title_terms = set(keywords(title))
            previous = None
            for match in SENTENCE.finditer(hit.chunk.text):
                start, end = match.span()
                while start < end and hit.chunk.text[start].isspace():
                    start += 1
                # Resolve a sentence-initial pronoun with its immediately preceding sentence.
                left_neighbor = previous
                previous = (start, end)
                if (left_neighbor and left_neighbor[1] <= start and start - left_neighbor[1] <= 2
                        and end - left_neighbor[0] <= 475 and re.match(r"(?:Он[аои]?|Это)\b", hit.chunk.text[start:])):
                    start = left_neighbor[0]
                if end - start < 14:
                    continue
                # Bound infobox rows and unusually long sentences without losing source offsets.
                for left in range(start, end, 380):
                    right = min(end, left + 475)
                    body = set(keywords(hit.chunk.text[left:right]))
                    overlap = cues & body
                    value = sum(min(len(term), 10) for term in overlap)
                    value += 2 * len(cues & title_terms - overlap) + 5 * (title in focus) + 1 / (1 + rank)
                    if english_name and re.search(r"англ\.\s*\**[a-z]", hit.chunk.text[left:right], re.I):
                        value += 20
                    if overlap or title in focus:
                        ranked.append(Passage(hit, left, right, value))
        result, seen = [], set()
        for passage in sorted(ranked, key=lambda p: -p.relevance):
            key = (passage.hit.chunk.doc_id, passage.quote.strip())
            if key not in seen:
                seen.add(key)
                result.append(passage)
                if len(result) == limit:
                    break
        return result


def evidence_views(hits, ranges):
    views = []
    for hit in hits:
        bounds = ranges.get(hit.chunk.chunk_id)
        if bounds is None:
            continue
        start, end = bounds
        original = hit.chunk
        chunk = original.model_copy(update={"text": original.text[start:end], "char_start": original.char_start + start,
                                             "char_end": original.char_start + end})
        views.append(hit.model_copy(update={"chunk": chunk}))
    return views


def contains_name(text, name):
    tokens, name_tokens = words(text), words(name)
    return bool(name_tokens) and any(tokens[i:i + len(name_tokens)] == name_tokens for i in range(len(tokens)))


def question_subject(question):
    quoted = re.search(r"«([^»]+)»", question)
    if quoted:
        return quoted[1]
    return next((word for word in re.findall(r"\b[А-ЯЁA-Z][\w’'-]+", question)
                 if stem(word) not in STOP and len(word) > 1), "")


def retry_query(question, suggested):
    original = words(question)
    proposed = words(suggested)
    subject = question_subject(question)
    if proposed and set(proposed) != set(original) and (not subject or contains_name(suggested, subject)):
        return suggested.strip()[:280]
    tokens = re.findall(r"[^\W_]+(?:['’-][^\W_]+)*", question)
    useful = list(dict.fromkeys(t for t in tokens if (len(t) > 2 or t == subject) and stem(t) not in STOP))
    focused = " ".join(useful)[:280]
    if focused and set(words(focused)) != set(original):
        return focused
    return " ".join([*useful[:6], "сведения", "источник"])[:280]


def bridge_options(catalog, target, relation, hits, world):
    subjects = catalog.mentions(relation)
    if not subjects:
        return []
    # The title supplies the subject for biographical sentences that use a pronoun.
    passages = catalog.passages(relation + (" мир планета" if world else ""), hits, titles=subjects, limit=220)
    options = []
    subject_terms = {w for title in subjects for w in words(title)}
    relation_terms = set(keywords(relation)) - subject_terms
    arrival = bool(re.search(r"попа[лс]|оказал|занес|прибыл", relation, re.I))
    target_words = set(keywords(target))
    for p in passages:
        linked = catalog.mentions(p.quote)
        if p.hit.chunk.title not in subjects and not (set(linked) & set(subjects)):
            continue
        if world:
            labels = re.finditer(r"(?i:\b(?:мир(?:е|а|у|ом)?|планет(?:а|е|у|ой|ы)))"
                                 r"(?:\s+(?i:смерти))?\s+(?:(?i:под названием|по имени)\s+)?"
                                 r"[«*]*(?P<name>[А-ЯЁA-Z][а-яёa-z-]+(?:[ -][А-ЯЁA-Z][а-яёa-z-]+)*)",
                                 p.quote)
            for label in labels:
                name = label["name"]
                if name not in linked.values():
                    linked[name] = name
        for title, mention in linked.items():
            if title in subjects:
                continue
            before = p.quote[:p.quote.index(mention)].replace("*", "").rstrip()
            predicate = set(keywords(before)) & relation_terms
            previous = p.hit.chunk.text[max(0, p.start - 150):p.start]
            event = arrival and bool(re.search(r"попа[лс]|оказал|занес|прибыл", previous + before, re.I))
            if world:
                typed = re.search(r"\b(?:мир(?:е|а|у|ом)?|планет(?:а|е|у|ой|ы))"
                                  r"(?:\s+(?:смерти|под|названием|по|имени))*\s*$", before, re.I)
                located = re.search(r"\b(?:на|в)\s*$", before, re.I)
                if not (typed or located and catalog.describes_world(title) and (predicate or event)):
                    continue
                strength = 2 * bool(typed or catalog.describes_world(title)) + bool(predicate or event)
            else:
                governing = words(before)[-1:]
                if not governing or governing[0] not in target_words or not predicate:
                    continue
                strength = 3
            score = 20 * strength + p.relevance
            if world and typed and event and set(words(before)) & subject_terms:
                score += 16
            if p.hit.chunk.title in subjects:
                score += 5
            options.append((score, p, title, mention))
    chosen, seen = [], set()
    best = max((row[0] for row in options), default=0)
    for score, p, title, mention in sorted(options, key=lambda row: -row[0]):
        if score < best - 3:
            break
        if title not in seen:
            seen.add(title)
            chosen.append((p, title, mention))
            if len(chosen) == 3:
                break
    return chosen


def named_answer(target, quote):
    """Read a directly named property from a source span, preserving its spelling."""
    if not re.search(r"называ|названи|имен[уе]", target, re.I):
        return ""
    if re.search(r"англо|английск", target, re.I):
        match = re.match(r"\s*\*\*[^*]+\*\*\s*\(англ\.\s*\*\*([A-Z][^*\n]+)\*\*", quote)
        return match[1].strip() if match else ""
    cue = r"(?:под (?:именем|названием)|известн[а-яё]*[^.;:]{0,40}?\bкак|называ[а-яё]+)"
    names = {m[1] for m in re.finditer(cue + r"\s+(?:«|\*\*)([А-ЯЁA-Z][^*»\n]{0,70})(?:»|\*\*)", quote)}
    if not names:
        # A directly governed proper noun can supply a requested object's name.
        asked = re.search(r"называ\w+\s+([а-яё-]+)", target, re.I)
        if asked:
            names = {m[2] for m in re.finditer(r"\b([а-яё-]+)\s+([А-ЯЁ][а-яё-]+)(?=[).,;]|$)", quote)
                     if stem(m[1]) == stem(asked[1])}
    return next(iter(names)) if len(names) == 1 else ""


AFFILIATION = re.compile(
    r"(?P<subject>[А-ЯЁ][\w’-]+(?:\s+[А-ЯЁ][\w’-]+)*)\s+"
    r"(?:стал[аи]?|был[аи]?|является)\s+(?P<role>[а-яё-]+)\s+"
    r"(?P<group>[А-ЯЁ][\w’-]+(?:\s+[А-ЯЁ][\w’-]+)*)"
)


def attributed_role(claim, passage):
    """Return the source's contiguous attribution only for a named subject and role."""
    subject = re.escape(claim["subject"])
    attribution = re.compile(subject + r"\s*(?:,|[—–])\s*(?:[а-яё]+\s+){0,2}"
                             r"(?P<role>[а-яё-]+)\s+(?P<group>[А-ЯЁ][\w’-]+(?:\s+[А-ЯЁ][\w’-]+)*)")
    for match in attribution.finditer(passage.quote.replace("**", "")):
        if stem(match["role"]) != stem(claim["role"]) or re.search(r"\b(?:не|якобы)\b", match[0]):
            continue
        if not contains_name(match["group"], claim["group"]):
            return match[0]
    return ""


def supports_requested_list(question, quote):
    exhaustive = re.search(r"\b(?:всех|каждого|каждую)\b", question, re.I)
    asks_names = re.search(r"\b(?:звали|имен[аи]|имён|имен)\b", question, re.I)
    if not (exhaustive and asks_names):
        return True
    # For an exhaustive list, require the source to identify it as complete.
    return bool(re.search(r"\b(?:все|оба|обе|полный (?:перечень|список)|единственн\w+)\b", quote, re.I)
                and re.search(r"[:,]|\sи\s", quote))
