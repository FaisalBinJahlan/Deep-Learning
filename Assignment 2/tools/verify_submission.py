"""Verify the packaged notebook evidence without importing ML libraries."""
import ast
import base64
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
checks = {}


def require(name, condition):
    checks[name] = bool(condition)
    if not condition:
        raise AssertionError(name)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def definitions(tree):
    return {n.name: ast.dump(n, include_attributes=False) for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}


def verify():
    notebook_path = ROOT / 'ARTI_502_Assignment_2_Colab.ipynb'
    nb = json.loads(notebook_path.read_text(encoding='utf-8'))
    notebook_definitions = {}
    code_count = 0
    for cell in nb['cells']:
        if cell['cell_type'] != 'code':
            continue
        code_count += 1
        notebook_definitions.update(definitions(ast.parse(''.join(cell['source']))))
    require('all_32_notebook_code_cells_parse', code_count == 32)
    exported = definitions(ast.parse((ROOT / 'assignment_2_cifar.py').read_text(encoding='utf-8')))
    require('all_notebook_definitions_identical_in_python_export',
            all(exported.get(k) == v for k, v in notebook_definitions.items()))
    require('no_saved_error_outputs', not any(o.get('output_type') == 'error'
            for c in nb['cells'] for o in c.get('outputs', [])))
    provenance = json.loads((ROOT / 'results/provenance.json').read_text(encoding='utf-8'))
    original_path = ROOT / provenance['original_notebook_file']
    require('original_notebook_sha256_preserved',
            digest(original_path.read_bytes()) == provenance['source_notebook_sha256'])
    require('published_notebook_sha256',
            digest(notebook_path.read_bytes()) == provenance['published_notebook_sha256'])
    original_nb = json.loads(original_path.read_text(encoding='utf-8'))
    require('only_markdown_changed_in_published_notebook',
            len(nb['cells']) == len(original_nb['cells']) and
            all(new == old for new,old in zip(nb['cells'],original_nb['cells'])
                if old['cell_type'] == 'code') and
            nb['metadata'] == original_nb['metadata'])
    for figure in provenance['figures']:
        saved_outputs = nb['cells'][figure['notebook_cell_one_based']-1]['outputs']
        embedded_hashes = []
        for output in saved_outputs:
            encoded = output.get('data', {}).get('image/png')
            if encoded:
                encoded = ''.join(encoded) if isinstance(encoded, list) else encoded
                embedded_hashes.append(digest(base64.b64decode(encoded)))
        require('exact_embedded_figure_' + Path(figure['file']).stem,
                digest((ROOT / figure['file']).read_bytes()) == figure['sha256']
                and figure['sha256'] in embedded_hashes)
    results = json.loads((ROOT / 'results/observed_results.json').read_text(encoding='utf-8'))
    lookup = {r['evaluation']: r for r in results['metrics']}
    for name, row in lookup.items():
        require('accuracy_count_consistency_' + name.replace(' ', '_'),
                abs(row['correct']/row['n'] - row['accuracy']) < 1e-10)
    final = lookup['Selected final test']
    require('final_test_is_9937_of_10000', final['correct'] == 9937 and final['n'] == 10000)
    require('validation_is_4981_of_5000', lookup['Selected validation']['correct'] == 4981
            and lookup['Selected validation']['n'] == 5000)
    final_output = ''.join(''.join(o.get('text', [])) for c in nb['cells']
                          for o in c.get('outputs', []) if o.get('output_type') == 'stream')
    require('final_metrics_present_in_original_output',
            'Final test accuracy: 99.37% (9937/10000)' in final_output)
    with (ROOT / 'results/confusion_matrix.csv').open(encoding='utf-8', newline='') as stream:
        cm = [[int(x) for x in row[1:]] for row in list(csv.reader(stream))[1:]]
    require('confusion_matrix_all_ten_class_row_totals', len(cm) == 10 and all(sum(row) == 1000 for row in cm))
    require('confusion_matrix_diagonal_matches_final_accuracy', sum(cm[i][i] for i in range(10)) == 9937)
    expected_files=['README.md','REPORT.md','reports/ARTI502_Assignment2_Report.pdf',
                    'assignment_2_cifar.py','requirements.txt','requirements-observed.txt',
                    '.gitignore','.gitattributes','REFERENCES.md','START_HERE_AR.md']
    require('required_deliverables_present', all((ROOT/p).is_file() for p in expected_files))
    require('pdf_has_header', (ROOT/'reports/ARTI502_Assignment2_Report.pdf').read_bytes().startswith(b'%PDF-'))
    require('no_model_weights_or_raw_dataset_in_source_upload', not any(
        p.suffix.lower() in {'.pt','.pth','.ckpt','.safetensors','.tar','.gz'}
        for p in ROOT.rglob('*') if p.is_file() and 'original-evidence' not in p.parts))
    design_path = ROOT/'reports/DESIGN_PROVENANCE.json'
    if design_path.exists():
        design = json.loads(design_path.read_text(encoding='utf-8'))
        for entry in design['dark_evidence']:
            require('dark_evidence_hash_' + Path(entry['file']).stem,
                    digest((ROOT/entry['file']).read_bytes()) == entry['sha256'])
            if 'original_figure' in entry:
                require('dark_frame_preserves_recorded_figure_' + Path(entry['file']).stem,
                        digest((ROOT/entry['original_figure']).read_bytes()) == entry['original_figure_sha256'])
            if 'source_sha256' in entry:
                source = ''.join(original_nb['cells'][entry['notebook_cell_one_based']-1]['source'])
                snippets = [source]
                for node in ast.parse(source).body:
                    segment = ast.get_source_segment(source,node)
                    if segment is not None: snippets.append(segment)
                require('dark_code_matches_recorded_source_' + Path(entry['file']).stem,
                        entry['source_sha256'] in {digest(s.encode()) for s in snippets})
    manifest = ROOT/'FILE_MANIFEST.json'
    if manifest.exists():
        file_hashes = json.loads(manifest.read_text(encoding='utf-8'))
        require('file_manifest_hashes', all((ROOT/rel).is_file() and digest((ROOT/rel).read_bytes()) == value
                                         for rel,value in file_hashes.items()))
    report = {'status':'passed', 'checks':checks,
              'notebook_definition_count':len(notebook_definitions),
              'scope':'Static code and saved-output consistency checks. No model training or inference rerun.',
              'limits':['Original Drive ZIP not included unless separately imported.',
                        'Exact ensemble blend weights are not printed in the notebook.',
                        'Historical test-access order is not certified by static inspection.',
                        'PDF layout was visually inspected separately.']}
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    verify()
