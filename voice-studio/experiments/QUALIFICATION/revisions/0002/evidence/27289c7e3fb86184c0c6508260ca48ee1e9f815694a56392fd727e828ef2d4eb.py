"""Conservative Studio output checks. No file access, model calls, or edits."""
import json
import re
from html.parser import HTMLParser
from studio_policy import patch_blocks


class Roots(HTMLParser):
    def __init__(self):
        super().__init__()
        self.counts = dict(html=0, head=0, body=0)
        self.text_element = None
        self.template_depth = 0
    def handle_starttag(self, tag, attrs):
        if self.text_element:
            return
        if tag in ('textarea', 'title'):
            self.text_element = tag
            return
        if tag == 'template':
            self.template_depth += 1
        if not self.template_depth and tag in self.counts:
            self.counts[tag] += 1
    def handle_endtag(self, tag):
        if self.text_element:
            if tag == self.text_element:
                self.text_element = None
            return
        if tag == 'template' and self.template_depth:
            self.template_depth -= 1


def roots(text):
    parser = Roots()
    parser.feed(text)
    return parser.counts


def full_snapshots(messages, recovery=False):
    """Use only this turn's full reads, never assume stale earlier files match."""
    if recovery:
        payload = json.loads(messages[1]['content'])
        confirmed = set(payload.get('confirmed_file_paths', []))
        files = [f for f in payload.get('known_file_reads', [])
                 if isinstance(f, dict) and f.get('path') in confirmed]
    else:
        last_user = max((i for i,m in enumerate(messages) if m.get('role') == 'user'), default=-1)
        files = []
        for message in messages[last_user+1:]:
            if message.get('role') != 'tool' or message.get('tool_name') != 'readFiles':
                continue
            try:
                result = json.loads(message.get('content', ''))
            except (ValueError, TypeError):
                continue
            if isinstance(result, dict) and isinstance(result.get('files'), list):
                files.extend(result['files'])
    known = {}
    for file in files:
        if not isinstance(file, dict) or not isinstance(file.get('path'), str):
            continue
        path = file['path']
        known.pop(path, None)  # New partial read invalidates an older full read.
        if not isinstance(file.get('content'), str):
            continue
        ranged = any(k in file for k in ('startLine','endLine','totalLines'))
        if ranged and not (all(type(file.get(k)) is int for k in ('startLine','endLine','totalLines'))
                           and file['startLine'] == 1 and file['endLine'] == file['totalLines']):
            continue
        known[path] = file['content']
    return known


def validate_structure(content, messages, recovery=False):
    blocks = patch_blocks(content)
    attempted = bool(re.search(r'^<<<<<<< SEARCH\r?$|^>>>>>>> REPLACE\r?$', content, re.M))
    if attempted and any(len(re.findall('^'+re.escape(marker)+r'\r?$', content, re.M)) != len(blocks)
           for marker in ('<<<<<<< SEARCH','=======','>>>>>>> REPLACE')):
        raise ValueError('Studio returned malformed change blocks. No edits were returned.')
    known = full_snapshots(messages, recovery)
    originals = dict(known)
    changed = set()
    for path, search, replacement in blocks:
        if path not in known:
            continue  # Studio owns unknown, partial, and new-file application.
        source = known[path]
        if search:
            first = source.find(search)
            if first < 0 or source.find(search, first + 1) >= 0:
                raise ValueError('Studio edit does not uniquely match the current full read. No edits were returned.')
            known[path] = source.replace(search, replacement, 1)
        elif source:
            raise ValueError('Studio edit used an empty search for a nonempty file. No edits were returned.')
        else:
            known[path] = replacement
        changed.add(path)
    for path in changed:
        if path.lower().endswith(('.html', '.htm')):
            before, after = roots(originals[path]), roots(known[path])
            if any(after[tag] > max(1, before[tag]) for tag in after):
                raise ValueError('Studio edit introduces duplicate HTML document roots. No edits were returned.')
        if path.lower().endswith('.css'):
            # Detect accidental HTML documents in CSS, not CSS syntax/brace guesses.
            if re.match(r'\s*(?:<!doctype\s+html|<html(?:\s|>))', known[path], re.I):
                raise ValueError('Studio returned an HTML document for a CSS file. No edits were returned.')


def promise_only(content, messages):
    """Only an unambiguous, entire future-action promise, not explanations/questions."""
    latest = next((m.get('content','') for m in reversed(messages) if m.get('role') == 'user'), '')
    if not re.match(r'\s*(?:please\s+)?(?:create|build|edit|change|add|update|replace|make|implement|fix)\b', latest, re.I):
        return False
    if re.search(r'\b(?:if|once|when|unless|after|until|need|please|cannot|can.t|provide|missing)\b', content, re.I):
        return False
    return bool(re.fullmatch(r"\s*I(?: will|'ll|’ll) (?:now )?(?:create|build|edit|change|add|update|replace|implement|fix) [^\n?`<>]{1,240}[.!]?\s*", content, re.I))
