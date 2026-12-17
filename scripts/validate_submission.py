"""Validate local submission files; do not certify missing scientific evidence."""
from pathlib import Path
import csv
import hashlib
import json
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://github.com/muyun-yang/CACTest'


def pdf_text(path):
    return subprocess.check_output(['pdftotext','-layout',str(path),'-'],text=True)


def main():
    paper=ROOT/'deliverables/T10_SLLM_Final_Paper.pdf'
    slides=ROOT/'deliverables/T10_SLLM_Final_Presentation.pdf'
    assert paper.is_file() and slides.is_file()
    pages=[p for p in pdf_text(paper).split('\f') if p.strip()]
    deck=[p for p in pdf_text(slides).split('\f') if p.strip()]
    assert URL in pages[0], 'Missing paper first-page repository URL'
    assert URL in deck[0] and URL in deck[-1], 'Missing presentation first/last URL'
    refs=next(i for i,p in enumerate(pages,1) if 'R EFERENCES' in p or 'REFERENCES' in p)
    assert 8<=refs<=10, 'Body exceeds the current 8–10-page submission target'
    assert (ROOT/'LICENSE').is_file()
    assert (ROOT/'README.md').is_file()
    assert (ROOT/'requirements.txt').is_file()
    assert (ROOT/'environments/requirements-eval.txt').is_file()
    with (ROOT/'COMPUTE_LEDGER.csv').open() as f:
        rows=list(csv.reader(f))
        assert all(len(r)==len(rows[0]) for r in rows), 'Malformed compute ledger'
    large=[str(p.relative_to(ROOT)) for p in ROOT.rglob('*') if p.is_file() and p.stat().st_size>100_000_000]
    assert not large, f'Files exceed GitHub limit: {large}'
    missing=[]
    for target in re.findall(r'\]\(([^)]+)\)',(ROOT/'README.md').read_text()):
        if not target.startswith(('https://','http://','#')) and not (ROOT/target).exists():
            missing.append(target)
    assert not missing, f'Broken local README links: {missing}'
    report=dict(local_file_checks_passed=True,paper_pages=len(pages),references_start_page=refs,
        slides=len(deck),paper_first_page_repo=True,slide_first_last_repo=True,
        no_file_over_100mb=True,scientific_and_release_readiness=False,
        unresolved='See READY_STATUS.md; do not treat file validation as evidence completeness',
        sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (paper,slides)})
    dest=ROOT/'submission_admin/VALIDATION.json';dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
