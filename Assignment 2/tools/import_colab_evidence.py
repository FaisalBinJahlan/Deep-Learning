"""Validate and safely import a user-downloaded Colab evidence ZIP.

Usage: python tools/import_colab_evidence.py PATH_TO_RESULTS_ZIP
Only small JSON/CSV/PNG/TXT/MD files are extracted. No pickle is loaded.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    observed = json.loads((root/'results/observed_results.json').read_text(encoding='utf-8'))
    expected = {r['evaluation']:r for r in observed['metrics']}
    target = root/'original-evidence'
    if target.exists():
        raise SystemExit('original-evidence already exists. Preserve it and choose a separate copy of the repository for another import.')
    allowed = {'.json','.csv','.png','.txt','.md'}
    with zipfile.ZipFile(args.archive) as archive:
        infos = [i for i in archive.infolist() if not i.is_dir()]
        if len({i.filename for i in infos}) != len(infos):
            raise ValueError('Duplicate archive paths are not accepted.')
        total = 0
        for info in infos:
            path = PurePosixPath(info.filename)
            if path.is_absolute() or '..' in path.parts or '\\' in info.filename or ':' in info.filename:
                raise ValueError('Unsafe archive path: '+info.filename)
            if path.suffix.lower() not in allowed:
                raise ValueError('Unexpected file type in evidence ZIP: '+info.filename)
            total += info.file_size
            if info.file_size > 64*1024**2 or total > 256*1024**2:
                raise ValueError('Evidence archive exceeds the importer size limits.')
        def read_unique(name):
            matches=[i for i in infos if PurePosixPath(i.filename).name == name]
            if len(matches)!=1:
                raise ValueError('Expected exactly one '+name)
            return json.loads(archive.read(matches[0]))
        final=read_unique('final_results.json')
        frozen=read_unique('selection_frozen.json')
        mapping={'final_test':'Selected final test','final_validation':'Selected validation',
                 'clean_train':'Selected full clean training set','baseline_test':'Baseline test',
                 'scratch_reference_test':'Validation-selected scratch model test'}
        for field,label in mapping.items():
            actual=final[field]; recorded=expected[label]
            for key in ['correct','n']:
                if actual[key]!=recorded[key]: raise ValueError(f'{field}.{key} differs from the notebook.')
            if not math.isclose(actual['loss'],recorded['loss'],abs_tol=0.00000051):
                raise ValueError(field+' loss differs from the printed notebook precision.')
            if not math.isclose(actual['accuracy'],recorded['accuracy'],abs_tol=1e-10):
                raise ValueError(field+' accuracy differs from the notebook.')
        weights=frozen['weights'];members=frozen['members']
        if len(weights)!=len(members) or not weights or any(not math.isfinite(w) or w<0 for w in weights) or not math.isclose(sum(weights),1,abs_tol=1e-8):
            raise ValueError('Invalid ensemble weight specification.')
        if final.get('selection') != frozen:
            raise ValueError('Final metrics and frozen selection disagree.')
        for info in infos:
            destination=target.joinpath(*PurePosixPath(info.filename).parts)
            destination.parent.mkdir(parents=True,exist_ok=True)
            with archive.open(info) as src,destination.open('wb') as dst:
                shutil.copyfileobj(src,dst)
    summary={'status':'original_colab_evidence_imported_and_metrics_matched',
             'archive_sha256':hashlib.sha256(args.archive.read_bytes()).hexdigest(),
             'selection':frozen,'note':'This import checks consistency, not historical access order or checkpoint inference.'}
    (target/'IMPORT_VERIFICATION.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print('Original evidence imported and matched the notebook. Exact frozen weights: '+str(weights))


if __name__=='__main__':
    main()
