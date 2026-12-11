"""Read-only anonymous package integrity audit. No model imports or executions."""
from pathlib import Path
import ast, hashlib, json, re, sys, urllib.parse

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]

def scan_text(text, location):
    # General patterns only: the private packaging audit checks source-specific identities.
    patterns = {
        'personal absolute path': r'(?i)(?:(?<![A-Za-z0-9_])[A-Z]:\\|/(?:home|Users)/[A-Za-z0-9_.-]+/)',
        'email address': r'(?<![\w.])[A-Za-z0-9_.+%-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}',
        'credential': r'(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)',
    }
    for label, pattern in patterns.items():
        assert not re.search(pattern, text), f'{label}: {location}'

def main():
    manifest = json.loads((ROOT/'provenance/FILE_MANIFEST.json').read_text(encoding='utf8'))
    files = {r['path']: r for r in manifest['files']}
    actual = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file()}
    assert actual == set(files) | {'provenance/FILE_MANIFEST.json'}, 'Unexpected or missing files'
    py_count=0; json_count=0; pdf_count=0
    try:
        from pypdf import PdfReader
    except ImportError:
        PdfReader=None
    for rel in sorted(actual):
        p=ROOT/rel
        assert not p.is_symlink(), rel
        assert not any(x in {'.git','.svn','.hg','__pycache__','.venv','node_modules'} for x in p.relative_to(ROOT).parts), rel
        assert p.name not in {'.env','.DS_Store','Thumbs.db','.git-credentials','.netrc','id_rsa','id_ed25519'}, rel
        data=p.read_bytes()
        if rel in files:
            assert len(data)==files[rel]['size'], f'Size mismatch: {rel}'
            assert hashlib.sha256(data).hexdigest()==files[rel]['sha256'], f'Hash mismatch: {rel}'
        if p.suffix=='.py':
            ast.parse(data.decode('utf8'), filename=rel); py_count+=1
        if p.suffix=='.json':
            json.loads(data); json_count+=1
        if p.suffix=='.pdf':
            pdf_count+=1
            if PdfReader:
                r=PdfReader(p)
                assert not r.metadata, f'PDF metadata: {rel}'
                assert '/Metadata' not in r.trailer['/Root'], rel
                assert not list(r.attachments), rel
                assert not r.trailer.get('/ID'), rel
                for page in r.pages:
                    assert not page.get('/Annots') and not page.get('/Metadata'), rel
                    scan_text(page.extract_text() or '', rel)
                for generation, objects in r.xref.items():
                    for oid in objects:
                        if not oid: continue
                        from pypdf.generic import IndirectObject
                        obj=IndirectObject(oid,generation,r).get_object()
                        scan_text(str(obj),rel)
                        if hasattr(obj,'get_data'):
                            scan_text(obj.get_data().decode('latin1',errors='replace'),rel)
        if p.suffix not in {'.pdf','.png','.jpg','.jpeg','.gif','.webp'}:
            scan_text(data.decode('utf8'),rel)
    alignment=json.loads((ROOT/'provenance/IMPLEMENTATION_ALIGNMENT.json').read_text())
    for check in alignment['checks']:
        text=(ROOT/check['file']).read_text(encoding='utf8').splitlines()
        assert all(check['source_text_marker'] in text[i-1] for i in check['lines']), check['setting']
    print(f'[ok] Manifest and anonymity patterns: {len(actual)} files')
    print(f'[ok] Static syntax: {py_count} Python files; JSON parsing: {json_count} files')
    print(f'[ok] Static implementation markers: {len(alignment["checks"])}')
    print(f'[ok] PDF metadata/object inspection: {pdf_count} PDFs' if PdfReader else f'[note] PDF object checks skipped for {pdf_count} files; install pypdf to repeat packaging checks')
    print('[ok] No training, model inference or benchmark was executed by this audit')

if __name__=='__main__':
    main()
