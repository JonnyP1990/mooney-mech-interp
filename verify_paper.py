"""Check archived inputs and recompute key results with the Python standard library."""
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import re
from statistics import mean

from paper_inputs import check_text_hash, local_input

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'experiment_results'
SWEEPS = RESULTS / 'holistic_analysis'


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        yield from csv.DictReader(handle)


def check(name, value, expected, tolerance=0.0005):
    if not math.isclose(value, expected, abs_tol=tolerance, rel_tol=0):
        raise ValueError(f'{name}: got {value}, expected {expected}')
    print(f'{name}: {value:.4f}')


def verify_inputs(provenance, metadata):
    files = {metadata: provenance['metadata_sha256'],
             SWEEPS / 'cv_accuracy_by_layer.csv': provenance['cv_sha256']}
    files.update({SWEEPS / f: h for f, h in provenance['steering_sha256'].items()})
    for task in ('symmetric_task', 'detection_task'):
        record = ROOT / 'followups' / task / 'FROZEN.txt'
        for line in record.read_text(encoding='utf-8').splitlines():
            match = re.match(r'^([0-9a-f]{64})  (\S+)', line)
            if match:
                digest, name = match.groups()
                path = ROOT / name
                # The original freeze records predate the move to docs/analysis-plans.
                if path.parent == ROOT / 'docs/superpowers/specs':
                    path = ROOT / 'docs/analysis-plans' / path.name
                if files.setdefault(path, digest) != digest:
                    raise ValueError(f'Conflicting hashes for {name}')
    counts = Counter(check_text_hash(path, digest) for path, digest in files.items())
    print(f"Input hashes: {counts['exact']} exact, {counts['line endings']} matched after LF/CRLF conversion")


def categorisation(metadata, held):
    signed = defaultdict(list)
    for r in rows(metadata):
        if r['base_name'] not in held or r['is_warped'] != 'False':
            continue
        z = math.log(float(r['prob_face_total']) / float(r['prob_object_total']))
        # Reverse the signs for objects and inverted images to get the
        # upright-minus-inverted log odds of the correct response.
        if (r['source_dir'] == 'objects') != (r['is_flipped'] == 'True'):
            z = -z
        signed[r['is_scrambled'], r['image_type'], r['source_dir']].append(z)

    def fie(scrambled, image):
        return (2 * mean(signed[scrambled, image, 'faces'])
                - 2 * mean(signed[scrambled, image, 'objects']))

    gray, mooney = (fie('False', image) for image in ('greyscale', 'mooney'))
    check('Greyscale FIE (log odds)', gray, 0.456)
    check('Mooney FIE (log odds)', mooney, 1.213)
    reduction = mooney - gray - (fie('True', 'mooney') - fie('True', 'greyscale'))
    check('Reduction in Mooney amplification after scrambling', reduction, 0.836)


def detection():
    costs = defaultdict(list)
    for r in rows(ROOT / 'followups/detection_task/outputs/behaviour.csv'):
        if r['is_target'] == 'True' and r['condition'] in ('mooney_up', 'mooney_inv'):
            p = min(1 - 1e-6, max(1e-6, float(r['p_pos'])))
            sign = 1 if r['condition'] == 'mooney_up' else -1
            costs[r['task']].append(sign * math.log(p / (1 - p)))
    hits = {k: 2 * mean(v) for k, v in costs.items()}
    check('Mooney detection FIE', hits['face'] - mean(hits[k] for k in ('car', 'house', 'tv')), 0.749)
    check('Mooney car minus face cost', hits['car'] - hits['face'], 0.197)


def interventions():
    changes = [float(r['delta_p_face']) for r in rows(SWEEPS / 'steering_layer_sweep_results.csv')
               if r['layer'] == '7' and r['is_face'] == 'True' and r['direction'] == 'negative']
    check('Stage 7 steering, mean change in P(face)', mean(changes), -0.248)
    # The raw table indexes decoder layers from zero.
    blocked = [r for r in rows(SWEEPS / 'attention_knockout_results.csv') if r['first_blocked_layer'] == '7']
    for label, expected in [('True', 200), ('False', 28)]:
        subset = [r for r in blocked if r['is_face'] == label]
        if len(subset) != 200:
            raise ValueError('Expected 200 presentations per category')
        category = 'faces' if label == 'True' else 'objects'
        check(f'Face responses for {category} with access through layer 7',
              sum(float(r['p_face']) > 0.5 for r in subset), expected)


if __name__ == '__main__':
    manifest = json.loads((RESULTS / 'tables/provenance.json').read_text(encoding='utf-8'))
    metadata = local_input(RESULTS, manifest['metadata'])
    verify_inputs(manifest, metadata)
    categorisation(metadata, set(manifest['analysis_base_names']))
    detection()
    interventions()
