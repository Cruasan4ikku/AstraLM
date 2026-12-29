import re


_ARTICLE_HEADING = re.compile(r'^= (?!\=).+ =$')
_SECTION_HEADING = re.compile(r'^=+\s*(.*?)\s*=+$')
_WORD = re.compile(r"\b[\w'-]+\b", re.UNICODE)
_SENTENCE_END = re.compile(r"[.!?]+(?:[\"')\]]+)?(?=\s|$)")
_LIST_PREFIX = re.compile(r'^(?:[*#;:|•·]|\d+[.)])\s*')
_MARKUP = re.compile(r'\{\{|\}\}|\[\[|\]\]|<ref\b|</?table\b', re.IGNORECASE)
_NON_PROSE_SECTIONS = {
    'bibliography',
    'citations',
    'external links',
    'further reading',
    'notes',
    'references',
    'sources',
    'see also',
    'works cited',
}


def _is_reference_section(line):
    match = _SECTION_HEADING.match(line)
    name = match.group(1).strip().lower() if match else line.strip().lower()
    name = re.sub(r'^[=:;\s]+|[=:;\s]+$', '', name)
    return name in _NON_PROSE_SECTIONS


def filter_article(
    text,
    min_words=150,
    min_sentences=5,
    min_prose_ratio=0.65,
):
    if min_words < 1 or min_sentences < 1:
        raise ValueError('minimum words and sentences must be positive')
    if not 0.0 <= min_prose_ratio <= 1.0:
        raise ValueError('minimum prose ratio must be between 0 and 1')

    total_words = 0
    prose_words = 0
    prose_lines = []
    for raw_line in (text or '').splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _is_reference_section(line):
            break
        words = _WORD.findall(line)
        total_words += len(words)
        if (
            _SECTION_HEADING.match(line)
            or _LIST_PREFIX.match(line)
            or _MARKUP.search(line)
            or 'http://' in line.lower()
            or 'https://' in line.lower()
            or len(words) < 5
        ):
            continue
        prose_lines.append(line)
        prose_words += len(words)

    if total_words == 0:
        return None
    cleaned = '\n'.join(prose_lines)
    sentence_count = len(_SENTENCE_END.findall(cleaned))
    if (
        prose_words < min_words
        or sentence_count < min_sentences
        or prose_words / total_words < min_prose_ratio
    ):
        return None
    return cleaned


def iter_prose_articles(
    text_rows,
    stats=None,
    min_words=150,
    min_sentences=5,
    min_prose_ratio=0.65,
):
    counts = stats if stats is not None else {}
    counts.setdefault('accepted_articles', 0)
    counts.setdefault('rejected_articles', 0)
    title = None
    body = []

    def finish_article(article_title, article_body):
        if article_title is None:
            return None
        cleaned = filter_article(
            '\n'.join(article_body),
            min_words=min_words,
            min_sentences=min_sentences,
            min_prose_ratio=min_prose_ratio,
        )
        if cleaned is None:
            counts['rejected_articles'] += 1
            return None
        counts['accepted_articles'] += 1
        return article_title, cleaned

    for raw_row in text_rows:
        row = (raw_row or '').strip()
        if not row:
            continue
        if _ARTICLE_HEADING.match(row):
            article = finish_article(title, body)
            if article is not None:
                yield from article
            title = row
            body = []
        elif title is not None:
            body.append(row)

    article = finish_article(title, body)
    if article is not None:
        yield from article
