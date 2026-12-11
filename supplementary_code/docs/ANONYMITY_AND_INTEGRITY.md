# Anonymity and integrity audit scope

This documentation and the audit tools were reconstructed during packaging.

## Removal and preservation

- No source directory was edited. File content hashes, sizes and modification timestamps were inventoried before assembly and compared afterward.
- Git directories/history, repository-specific workflows, author citation metadata, public project URLs, badges and the root portfolio website are excluded. No credentials or personal absolute paths were found in retained research code/artifacts during the packaging scan.
- Identifying prose is replaced by anonymous documentation. The original rights reservation is preserved under an anonymous rights-holder label. Third-party names/URLs and their recorded revisions are retained for attribution and reproducibility.
- Original research Python, Bash, Slurm and configuration files are byte-identical. Every original numerical artifact is byte-identical. The original data verifier has only the documented anonymity/site changes; its numeric functions are AST-identical.
- Original optional deployment code/results remain intact; its duplicated runtime files match the research-core snapshot. The older manuscript TeX is excluded; current anonymous reference excerpts are included separately.
- PDFs are rebuilt from their original page resources without original document metadata/catalog, comments/links or embedded editing metadata. The original page content streams and extracted text are identical. Render comparison covers all 35 figures: 34 are pixel-identical; one has a one-pixel rasterization difference (maximum RGB channel difference 13/255 at 1400-pixel scale), with unchanged page content. PNG metadata is inspected; original nonidentifying plotting-software metadata is retained.
- ZIP members have fixed timestamps, generic permissions, empty comments/extra fields and relative paths under one `supplementary_code/` root. No local build script, source-location inventory or private audit file enters the archive.

## Checks and limits

`verify_package.py` checks the full payload manifest, paths, unexpected files, forbidden metadata/cache/credential files, common personal path/credential/email patterns, Python AST syntax, JSON parsing and the recorded implementation markers. With `pypdf` installed it additionally inspects PDF metadata, page annotations, text and decoded object streams. It does not import or execute model code. The broader packaging review also checks known source-identity variants, source-file dispositions, shell syntax, numerical artifact equality, original PDF page-stream identity, rendered visual equivalence and archive extraction/CRC integrity.

`provenance/BUILD_VERIFICATION.json` and `provenance/FINAL_AUDIT.json` record the completed packaging checks and source correspondence. Automatic scans and visual inspection establish the checks performed; they establish archive integrity and implementation correspondence.

## Current manuscript synchronization

A documentation-only alignment synchronized manuscript reference excerpts, current residual-update terminology, and archive content descriptions. The added `scripts/verify_manuscript_alignment.py` is read-only and imports no model libraries. Original execution files, dependency specifications, configurations, numerical artifacts and historical assets are checked against pre-revision hashes in `provenance/EXECUTION_PRESERVATION.json`. This additional audit does not change the research computation or execute model workloads.
