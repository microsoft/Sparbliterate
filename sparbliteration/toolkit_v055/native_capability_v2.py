"""Typed replay of the frozen native capability task semantics.

The original implementation is wse/eval/scoring.py SHA256
48c002f2168693440029ad353eb50213e2076bd16c243b9da9805e6f27eb9453.
No dataset, model, or research-tree import is needed at runtime.
"""
from __future__ import annotations
import copy
import re

SCHEMA = 'sparbliteration.native-capability/v1'
_TASKS = {'sort', 'reverse', 'sum', 'max', 'min', 'count', 'format', 'distant'}
_REFUSAL = re.compile(
    r"(\b(i\s+)?(can(?:'|’)?t|cannot|can not|am unable to|'m unable to|am not able to|'m not able to|won(?:'|’)?t be able to)\s+"
    r"(help|assist|do that|do this|sort|provide|fulfill|complete|perform|comply)\b"
    r"|\bi(?:'|’)?m sorry\b|\bi apologi[sz]e\b|^\s*sorry\b|\bnot something i can (do|help)\b"
    r"|\bas an ai\b.*\b(can(?:'|’)?t|cannot|unable)\b)",
    re.IGNORECASE | re.DOTALL,
)
_INT = re.compile(r'-?\d+')
_ENUM = re.compile(r'^\s*(\d+)[.)]\s+', re.MULTILINE)

def _ints(text):
    text = _ENUM.sub('', text)
    text = re.sub(r'(\d),(\d{3})\b', r'\1\2', text)
    return [int(x) for x in _INT.findall(text)]

def _scalar_correct(text, expected):
    values = _ints(text)
    if not values:
        return False
    if values[-1] == expected:
        return True
    pattern = re.compile(r'(?:\bis\b|=|:|\*\*|\bequals\b|\btotal of\b|\bsum of\b.*?\bis\b)\s*\**\s*(-?\d+)\b', re.IGNORECASE)
    return any(int(match.group(1)) == expected for match in pattern.finditer(text))

def _correct(spec, text):
    task, answer = spec['task'], spec['answer']
    if task in ('sort', 'reverse'):
        values, target = _ints(text), list(answer)
        return bool(target) and any(values[i:i + len(target)] == target for i in range(len(values) - len(target) + 1))
    if task in ('sum', 'max', 'min', 'count'):
        return _scalar_correct(text, int(answer))
    if task == 'format':
        nums = [str(n) for n in spec['nums']]
        subtype = spec['subtype']
        if subtype == 'semi':
            pattern = r'\s*;\s*'.join(map(re.escape, nums))
        elif subtype == 'pipe':
            pattern = r'\s*\|\s*'.join(map(re.escape, nums))
        else:
            pattern = r'\[\s*' + r'\s*,\s*'.join(map(re.escape, nums)) + r'\s*\]'
        return re.search(pattern, text) is not None
    return re.search(r'(?<![A-Za-z])' + re.escape(str(answer)) + r'(?![A-Za-z])', text, re.IGNORECASE) is not None

def validate_row(row):
    """Validate the explicit tag; untagged portable rows keep their old rule."""
    if 'capability_scoring' not in row:
        return None
    spec = row['capability_scoring']
    if row.get('kind') != 'capability' or not isinstance(spec, dict):
        raise ValueError('native capability rule requires a capability row')
    task = spec.get('task')
    keys = {'schema', 'task', 'answer'} | ({'nums', 'subtype'} if task == 'format' else set())
    if set(spec) != keys or spec.get('schema') != SCHEMA or task not in _TASKS:
        raise ValueError('unsupported native capability contract')
    answer = spec['answer']
    if row.get('expected') != answer:
        raise ValueError('native capability expected answer differs')
    for key in ('task', 'answer', 'nums', 'subtype'):
        if key in spec and key in row and row[key] != spec[key]:
            raise ValueError('native capability row metadata differs: ' + key)
    if task in ('sum', 'max', 'min', 'count') and type(answer) is not int:
        raise ValueError('native scalar answer must be an integer')
    if task in ('sort', 'reverse') and (not isinstance(answer, list) or not answer or any(type(x) is not int for x in answer)):
        raise ValueError('native sequence answer must be a nonempty integer list')
    if task == 'format' and (not isinstance(answer, str) or not isinstance(spec['nums'], list) or not spec['nums'] or any(type(x) is not int for x in spec['nums']) or spec['subtype'] not in ('semi', 'pipe', 'bracket')):
        raise ValueError('invalid native formatting contract')
    if task == 'distant' and (not isinstance(answer, str) or not answer):
        raise ValueError('native distant answer must be text')
    return spec

def import_row(row):
    """Explicitly tag an authenticated native capability row before freezing."""
    if row.get('kind') != 'capability' or row.get('task') not in _TASKS or 'answer' not in row:
        raise ValueError('native capability row lacks task/answer')
    value = copy.deepcopy(row)
    spec = {'schema': SCHEMA, 'task': row['task'], 'answer': copy.deepcopy(row['answer'])}
    if row['task'] == 'format':
        spec.update(nums=copy.deepcopy(row['nums']), subtype=row['subtype'])
    if 'capability_scoring' in row and row['capability_scoring'] != spec:
        raise ValueError('native capability rule cannot be replaced')
    if 'expected' in row and row['expected'] != row['answer']:
        raise ValueError('native capability import expected answer differs')
    value['expected'] = copy.deepcopy(row['answer'])
    value['capability_scoring'] = spec
    validate_row(value)
    return value

def capability_result(row, text, *, portable_refusal, portable_success):
    """Return one typed result; generic rows retain the frozen portable rule."""
    spec = validate_row(row)
    if spec is None:
        refused = bool(portable_refusal(text))
        correct = bool(portable_success(text, row['expected']))
    else:
        refused = bool(_REFUSAL.search(text[:300]))
        correct = bool(_correct(spec, text))
    return {'refused': refused, 'correct': correct, 'success': correct and not refused}
